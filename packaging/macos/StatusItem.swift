// ai-serve.app's own program (Contents/MacOS/ai-serve) and its icon in the macOS menu bar (owner 2026-12-08: a short
// status, up with the other small icons). It starts the app's launcher (packaging/macos/launcher, as
// Contents/MacOS/ai-serve-launch) as its child: the launcher copies ai-serve into its folder, shows the setup page or
// starts ai-serve. (Until alpha.4 the launcher exec'd into this program -- and then macOS showed no icon, owner's Mac
// test 2026-12-08, 5 of 5 starts.) Opening ai-serve again (Finder, Launchpad) opens the setup page or the dashboard
// here. It reads ai-serve's /api/status and /api/gpu/status from 127.0.0.1 every 5 s and runs `./ai-serve start|stop`
// when asked; it holds no secrets. It also reads /api/notices (backend/notices.py, owner 2026-12-13): what waits for
// the person is listed in the menu and counted next to the icon, and what the gateway marks `notify` pops up once as
// a system notification (a click opens the dashboard). The gateway decides what may pop up (the owner's settings,
// at most one per plugin and minute); the icon shows each notice id once.
//
//   ai-serve [--home <dir>] [--once] [--no-launch]   --once: print the status lines and end (no menu bar; for CI)
//                                                    --no-launch: the icon only, no launcher (for CI)
//
// Built by packaging/build_dmg.py with swiftc (macOS only): no package, no dependencies beyond AppKit.
import AppKit
import Foundation
import UserNotifications

let german = (Locale.preferredLanguages.first ?? "en").hasPrefix("de")
func t(_ en: String, _ de: String) -> String { german ? de : en }

struct Instance { let model: String; let ready: Bool; let generating: Bool; let tps: Double? }
struct Gpu { let name: String; let usedMB: Double; let totalMB: Double }
struct Snapshot {
    var up = false
    var instances: [Instance] = []
    var gpus: [Gpu] = []
    var generating: Bool { instances.contains { $0.generating } }
    var tps: Double { instances.compactMap { $0.generating ? $0.tps : nil }.reduce(0, +) }
}

/// One of /api/notices' notices (backend/notice_rules.py)
struct Notice { let id: Int; let source: String; let kind: String; let text: String; let notify: Bool; let allowed: Bool }

/// /api/notices -> (board start, notices), or nil when the gateway didn't answer (an older one has no /api/notices)
func parse(notices v: Any?) -> (Double, [Notice])? {
    guard let d = v as? [String: Any], let rows = d["notices"] as? [[String: Any]] else { return nil }
    let ns = rows.compactMap { r -> Notice? in
        guard let id = (r["id"] as? NSNumber)?.intValue, let text = r["text"] as? String else { return nil }
        return Notice(id: id, source: (r["source_name"] as? String) ?? (r["source"] as? String) ?? "",
                      kind: (r["kind"] as? String) ?? "", text: text, notify: (r["notify"] as? Bool) ?? false,
                      allowed: (r["allowed"] as? Bool) ?? false)
    }
    return ((d["started"] as? NSNumber)?.doubleValue ?? 0, ns)
}

/// Which notices pop up now: new ids marked notify. Nothing on the icon's first look -- what waited before it started
/// is in the menu, not a burst of notifications. A new board (the gateway restarted, ids from 1 again) is not a first
/// look: what it marks pops up.
struct Shown {
    var board: Double? = nil
    var ids = Set<Int>()
    mutating func fresh(_ board: Double, _ ns: [Notice]) -> [Notice] {
        let first = self.board == nil
        if self.board != board { ids.removeAll(); self.board = board }
        let out = ns.filter { $0.notify && !ids.contains($0.id) }
        ns.forEach { ids.insert($0.id) }
        return first ? [] : out
    }
}

func argValue(_ name: String) -> String? {
    let a = CommandLine.arguments
    guard let i = a.firstIndex(of: name), i + 1 < a.count else { return nil }
    return a[i + 1]
}

let home: URL = {
    if let h = argValue("--home") ?? ProcessInfo.processInfo.environment["AI_SERVE_HOME"] {
        return URL(fileURLWithPath: h, isDirectory: true)
    }
    return FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/ai-serve", isDirectory: true)
}()

/// AI_SERVE_PORT from the environment, else from ai-serve.local.env, else 8030 (as installer/cli.py gateway_port()).
let port: Int = {
    if let v = ProcessInfo.processInfo.environment["AI_SERVE_PORT"], let p = Int(v) { return p }
    if let text = try? String(contentsOf: home.appendingPathComponent("ai-serve.local.env"), encoding: .utf8) {
        for line in text.split(separator: "\n") {
            let s = line.trimmingCharacters(in: .whitespaces)
            if s.hasPrefix("AI_SERVE_PORT=") {
                let v = s.dropFirst("AI_SERVE_PORT=".count).trimmingCharacters(in: CharacterSet(charactersIn: "\"' "))
                if let p = Int(v) { return p }
            }
        }
    }
    return 8030
}()

let base = URL(string: "http://127.0.0.1:\(port)/")!

/// While the setup runs (no .setup-done yet, installer/wizard.py's .setup-url there): its page's address, else nil.
func setupPage() -> URL? {
    if FileManager.default.fileExists(atPath: home.appendingPathComponent(".setup-done").path) { return nil }
    guard let text = try? String(contentsOf: home.appendingPathComponent(".setup-url"), encoding: .utf8),
          let url = URL(string: text.trimmingCharacters(in: .whitespacesAndNewlines)),
          url.host == "127.0.0.1" else { return nil }
    return url
}

let settingUp = [t("ai-serve is being set up …", "ai-serve wird eingerichtet …"),
                 t("The setup page shows how far it got", "Die Einrichtungsseite zeigt, wie weit es ist")]

func fetchJSON(_ path: String, done: @escaping (Any?) -> Void) {
    let req = URLRequest(url: base.appendingPathComponent(path), cachePolicy: .reloadIgnoringLocalCacheData,
                         timeoutInterval: 3)
    URLSession.shared.dataTask(with: req) { data, resp, _ in
        guard let data = data, let http = resp as? HTTPURLResponse, http.statusCode == 200 else { done(nil); return }
        done(try? JSONSerialization.jsonObject(with: data))
    }.resume()
}

func number(_ v: Any?) -> Double? { (v as? NSNumber)?.doubleValue }

func parse(status: Any?, gpu: Any?) -> Snapshot {
    guard let s = status as? [String: Any] else { return Snapshot() }
    var snap = Snapshot(up: true)
    for d in s["instances"] as? [[String: Any]] ?? [] {
        guard let m = d["model"] as? String, (d["running"] as? Bool) ?? true else { continue }
        var name = (m as NSString).lastPathComponent
        if name.hasSuffix(".gguf") { name = String(name.dropLast(5)) }
        snap.instances.append(Instance(model: name, ready: (d["ready"] as? Bool) ?? false,
                                       generating: (d["generating"] as? Bool) ?? false, tps: number(d["tps"])))
    }
    for d in (gpu as? [String: Any])?["gpus"] as? [[String: Any]] ?? [] {
        guard let used = number(d["used"]), let total = number(d["total"]), total > 0 else { continue }
        snap.gpus.append(Gpu(name: (d["name"] as? String) ?? "GPU", usedMB: used, totalMB: total))
    }
    return snap
}

func snapshot(on queue: DispatchQueue, done: @escaping (Snapshot) -> Void) {
    let group = DispatchGroup()
    let got = Answers()   // a box: the callbacks run concurrently and may not mutate captured vars
    group.enter()
    fetchJSON("api/status") { v in got.set(\.status, v); group.leave() }
    group.enter()
    fetchJSON("api/gpu/status") { v in got.set(\.gpu, v); group.leave() }
    group.notify(queue: queue) { done(parse(status: got.status, gpu: got.gpu)) }
}

final class Answers: @unchecked Sendable {
    private let lock = NSLock()
    var status: Any?
    var gpu: Any?
    func set(_ key: ReferenceWritableKeyPath<Answers, Any?>, _ v: Any?) {
        lock.lock()
        self[keyPath: key] = v
        lock.unlock()
    }
}

func gb(_ mb: Double) -> String {
    let s = String(format: "%.1f", mb / 1024)
    return german ? s.replacingOccurrences(of: ".", with: ",") : s   // "2,2 von 24,0 GB" (owner's Mac test)
}

/// What the menu (and --once) says, top to bottom.
func lines(_ s: Snapshot, pending: String?) -> [String] {
    if let p = pending { return [p] }
    guard s.up else { return [t("ai-serve is not running", "ai-serve läuft nicht")] }
    var out = [t("ai-serve is running", "ai-serve läuft")]
    if s.instances.isEmpty { out.append(t("No model loaded", "Kein Modell geladen")) }
    for i in s.instances {
        let what: String
        if i.generating {
            what = i.tps.map { t("working, ", "rechnet, ") + String(format: "%.0f t/s", $0) } ?? t("working", "rechnet")
        } else {
            what = i.ready ? t("idle", "bereit") : t("loading", "lädt")
        }
        out.append("\(i.model) – \(what)")
    }
    for g in s.gpus {
        out.append("\(g.name): " + t("\(gb(g.usedMB)) of \(gb(g.totalMB)) GB in use", "\(gb(g.usedMB)) von \(gb(g.totalMB)) GB belegt"))
    }
    return out
}

/// The menu's notice lines: what waits and the settings let show
func noticeLines(_ ns: [Notice]) -> [String] { ns.filter { $0.allowed }.map { "\($0.source): \($0.text)" } }

if CommandLine.arguments.contains("--once") {
    let done = DispatchSemaphore(value: 0)
    snapshot(on: .global()) { s in
        print("\(base) (\(home.path))")
        (setupPage() != nil ? settingUp : lines(s, pending: nil)).forEach { print($0) }
        fetchJSON("api/notices") { v in
            for line in noticeLines(parse(notices: v)?.1 ?? []) { print(t("Waiting: ", "Wartet: ") + line) }
            done.signal()
        }
    }
    done.wait()
    exit(0)
}

/// System notifications: macOS's own (UNUserNotificationCenter; macOS asks the person once), else -- when this app
/// can't use them at all, e.g. unsigned and refused with an error -- AppleScript's `display notification`. A person
/// who said no in macOS gets none: that no is never worked around.
final class Notifier: NSObject, UNUserNotificationCenterDelegate {
    var onClick: (() -> Void)?
    private var center: UNUserNotificationCenter?
    private var useScript = false

    func start() {
        guard Bundle.main.bundleIdentifier != nil else { useScript = true; return }   // not run as an app
        let c = UNUserNotificationCenter.current()
        c.delegate = self
        center = c
        c.requestAuthorization(options: [.alert, .sound]) { [weak self] ok, err in
            if err != nil { self?.useScript = true }
            print("notifications: \(ok ? "allowed" : "not allowed")\(err.map { " -- \($0.localizedDescription); AppleScript instead" } ?? "")")
        }
    }

    func post(_ n: Notice) {
        if useScript || center == nil { script(n); return }
        let c = UNMutableNotificationContent()
        c.title = "ai-serve"
        c.subtitle = n.source
        c.body = n.text
        if n.kind == "needs_you" { c.sound = .default }
        center?.add(UNNotificationRequest(identifier: "ai-serve-\(n.id)", content: c, trigger: nil)) { [weak self] err in
            if let err = err {
                print("notification \(n.id): \(err.localizedDescription) -- AppleScript instead")
                self?.useScript = true
                self?.script(n)
            }
        }
    }

    /// the text goes as an argument, never into the script itself
    private func script(_ n: Notice) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        p.arguments = ["-e", "on run argv", "-e", "display notification (item 1 of argv) with title \"ai-serve\" subtitle (item 2 of argv)",
                       "-e", "end run", n.text, n.source]
        try? p.run()
    }

    func userNotificationCenter(_ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse,
                                withCompletionHandler done: @escaping () -> Void) {
        DispatchQueue.main.async { self.onClick?() }
        done()
    }

    // also while this app counts as active (it never has a window, but macOS may think so)
    func userNotificationCenter(_ center: UNUserNotificationCenter, willPresent notification: UNNotification,
                                withCompletionHandler done: @escaping (UNNotificationPresentationOptions) -> Void) {
        done([.banner, .sound])
    }
}

/// One icon per ai-serve folder, whichever path it was started from (owner's Mac test 2026-12-08: opening the app
/// again from a translocated copy started a second, invisible one): a lock on a file in the folder, held while it runs.
var lockFD: Int32 = -1
func onlyOne() -> Bool {
    try? FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
    let fd = open(home.appendingPathComponent(".status-icon.lock").path, O_CREAT | O_RDWR, 0o600)
    if fd < 0 { return true }   // can't tell: rather an icon too many than none
    if flock(fd, LOCK_EX | LOCK_NB) != 0 { close(fd); return false }
    lockFD = fd                 // stays open, so the lock lasts as long as this process
    return true
}

/// This app's own version, as the person sees it: 0.3.0 (its build)
let appVersion: String = {
    let info = Bundle.main.infoDictionary ?? [:]
    let v = info["CFBundleShortVersionString"] as? String ?? "?"
    if let b = info["CFBundleVersion"] as? String, !b.isEmpty, b != v { return "\(v) (\(b))" }
    return v
}()

/// The code this app brings differs from the one in ai-serve's folder: opening it means an update (or a change back)
func bringsOtherCode() -> Bool {
    guard let res = Bundle.main.resourceURL,
          let mine = try? String(contentsOf: res.appendingPathComponent("ai-serve/.bundle"), encoding: .utf8) else { return false }
    let there = (try? String(contentsOf: home.appendingPathComponent(".bundle"), encoding: .utf8)) ?? ""
    return mine.trimmingCharacters(in: .whitespacesAndNewlines) != there.trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Who holds the icon's lock (any version of the app: lsof, not a pid file only newer ones would write)
func lockHolders() -> [pid_t] {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
    p.arguments = ["-t", home.appendingPathComponent(".status-icon.lock").path]
    let out = Pipe()
    p.standardOutput = out
    p.standardError = FileHandle.nullDevice
    try? p.run()
    p.waitUntilExit()
    let text = String(data: out.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
    return text.split(separator: "\n").compactMap { pid_t($0.trimmingCharacters(in: .whitespaces)) }
        .filter { $0 != getpid() }
}

/// The running ai-serve is another version than this app (owner's Mac test of alpha.6: the new app saw the old one
/// run, opened its dashboard and ended -- no update happened, and nobody noticed): asked, the old one is stopped with
/// its apps and models, its icon ends, and this app goes on as the only one. False: not asked, or "not now".
func replaceRunning() -> Bool {
    if !bringsOtherCode() { return false }
    let alert = NSAlert()
    alert.messageText = t("Update ai-serve to version \(appVersion)?", "ai-serve auf Version \(appVersion) aktualisieren?")
    alert.informativeText = t("The ai-serve running now is stopped for it, with its apps and loaded models; they start again afterwards. Models and settings stay.",
                              "Das laufende ai-serve wird dafür beendet, mit seinen Apps und geladenen Modellen; danach startet es wieder. Modelle und Einstellungen bleiben.")
    alert.addButton(withTitle: t("Update", "Aktualisieren"))
    alert.addButton(withTitle: t("Not now", "Nicht jetzt"))
    NSApp.activate(ignoringOtherApps: true)
    if alert.runModal() != .alertFirstButtonReturn { return false }
    print("update to \(appVersion): stopping the running ai-serve")
    runCLI(["stop", "--all"])
    for pid in lockHolders() { kill(pid, SIGTERM) }
    for _ in 0..<30 {                       // its icon ends; then the lock is free
        if onlyOne() { return true }
        usleep(500_000)
    }
    print("the running icon didn't end -- no update now")
    return false
}

/// Another ai-serve of this user runs from another folder (backend/instance_lock.py: its gateway holds
/// ~/.ai-serve-running and wrote its folder and port there): (folder, port), or nil
func otherAiServe() -> (String, Int)? {
    let file = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".ai-serve-running")
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
    p.arguments = ["-t", file.path]
    let out = Pipe()
    p.standardOutput = out
    p.standardError = FileHandle.nullDevice
    try? p.run()
    p.waitUntilExit()
    let holders = String(data: out.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
    if holders.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return nil }
    guard let data = try? Data(contentsOf: file),
          let info = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let folder = info["home"] as? String else { return nil }
    let mine = home.resolvingSymlinksInPath().path
    if URL(fileURLWithPath: folder).resolvingSymlinksInPath().path == mine { return nil }
    return (folder, info["port"] as? Int ?? 0)
}

/// ./ai-serve <args> in ai-serve's folder, waited for (the second start, which then ends)
func runCLI(_ args: [String]) {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/bin/bash")
    p.arguments = [home.appendingPathComponent("ai-serve").path] + args
    p.currentDirectoryURL = home
    try? p.run()
    p.waitUntilExit()
}

/// Not in /Applications (opened from the disk image, or a copy): offer to move there. macOS asks "Open Anyway" for
/// every new copy of an app without a Developer ID (owner's Mac test 2026-12-08: twice in a row); a copy this app makes
/// itself carries no download mark. Done the way many Mac apps do it; the person opened this app knowingly.
/// Returns true when the moved copy was opened (this one then ends).
func offerMove() -> Bool {
    let here = Bundle.main.bundlePath
    if here.hasPrefix("/Applications/") || !here.hasSuffix(".app") { return false }
    if ProcessInfo.processInfo.environment["AI_SERVE_HOME"] != nil { return false }   // a test's own folder
    let alert = NSAlert()
    alert.messageText = t("Move ai-serve to Applications?", "ai-serve in „Programme“ verschieben?")
    let fromImage = here.contains("/AppTranslocation/") || here.hasPrefix("/Volumes/")
    let whereNow = fromImage ? t("It runs straight from the downloaded disk image.", "Es läuft gerade direkt aus dem heruntergeladenen Image.")
                             : t("It runs from here: \(here)", "Es läuft gerade von hier: \(here)")
    alert.informativeText = whereNow + "\n\n" + t(
        "In Applications it can be found again, and macOS asks only once. An older ai-serve there is replaced (it goes to the Bin); models and settings stay.",
        "In „Programme“ findet man es wieder, und macOS fragt nur einmal nach. Ein älteres ai-serve dort wird ersetzt (es kommt in den Papierkorb); Modelle und Einstellungen bleiben.")
    alert.addButton(withTitle: t("Move", "Verschieben"))
    alert.addButton(withTitle: t("Not now", "Nicht jetzt"))
    NSApp.activate(ignoringOtherApps: true)
    if alert.runModal() != .alertFirstButtonReturn { return false }
    let dest = URL(fileURLWithPath: "/Applications/ai-serve.app")
    if FileManager.default.fileExists(atPath: dest.path) {
        try? FileManager.default.trashItem(at: dest, resultingItemURL: nil)   // the older one, to the bin, not deleted
    }
    for cmd in [["/usr/bin/ditto", "--noqtn", here, dest.path], ["/usr/bin/xattr", "-dr", "com.apple.quarantine", dest.path]] {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: cmd[0])
        p.arguments = Array(cmd.dropFirst())
        try? p.run()
        p.waitUntilExit()
        if cmd[0].hasSuffix("ditto") && p.terminationStatus != 0 {
            print("move to Applications failed (ditto \(p.terminationStatus)) -- this copy goes on")
            return false
        }
    }
    print("moved to \(dest.path) -- opening that one once this one has ended")
    if lockFD >= 0 { close(lockFD); lockFD = -1 }   // the moved one takes the lock
    // not NSWorkspace.openApplication: with this app still running under the same bundle id, macOS only activated
    // this one and the moved copy never started (owner's Mac test of alpha.6). A helper outlives this process and
    // opens a new instance after it ended.
    let helper = Process()
    helper.executableURL = URL(fileURLWithPath: "/bin/sh")
    helper.arguments = ["-c", "sleep 2; /usr/bin/open -n \"$0\"", dest.path]
    try? helper.run()
    return true
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    let menu = NSMenu()
    var snap = Snapshot()
    var pending: String?   // a start/stop that runs right now
    var timer: Timer?
    var notices: [Notice] = []
    var shown = Shown()
    let notifier = Notifier()

    func applicationDidFinishLaunching(_ notification: Notification) {
        if let button = item.button {
            let img = NSImage(systemSymbolName: "cpu", accessibilityDescription: "ai-serve")
            img?.isTemplate = true
            button.image = img
            button.imagePosition = .imageLeft
            if img == nil { button.title = "ai" }
            button.toolTip = "ai-serve"
        }
        menu.delegate = self
        menu.autoenablesItems = false
        item.menu = menu
        notifier.onClick = { [weak self] in self?.openDashboard() }
        notifier.start()
        show()
        refresh()
        timer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in self?.refresh() }
        // into logs/app.log (the launcher sends this process's output there): whether the icon really is in the menu bar
        print("menu bar icon: created, button \(item.button != nil ? "yes" : "no"), from \(Bundle.main.bundlePath)")
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            let w = self?.item.button?.window
            let seen = w.map { $0.occlusionState.contains(.visible) } ?? false
            print("menu bar icon after 2 s: window \(w != nil ? "yes" : "no"), visible \(seen ? "yes" : "no")")
        }
    }

    // ai-serve opened again while this runs: as the launcher does, the dashboard (started first when needed)
    var launcher: Process?

    /// the app's launcher as this program's child (packaging/macos/launcher): setup page or ai-serve's start. A setup
    /// closed before its end ends the app too (the next start shows the page again).
    func startLauncher() {
        let script = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/ai-serve-launch")
        guard FileManager.default.isExecutableFile(atPath: script.path) else { return }
        let p = Process()
        p.executableURL = script
        var env = ProcessInfo.processInfo.environment
        env["AI_SERVE_HOME"] = home.path
        p.environment = env
        p.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                self?.launcher = nil
                if !FileManager.default.fileExists(atPath: home.appendingPathComponent(".setup-done").path) {
                    print("the setup ended before its end -- the app ends too")
                    NSApp.terminate(nil)
                }
                self?.refresh()
                self?.tellUpdated()
                self?.offerReplaceOther()
            }
        }
        do { try p.run(); launcher = p } catch { print("launcher didn't start: \(error)") }
    }

    /// once after the launcher brought new code in (it leaves .just-updated): say so -- an update was silent before
    /// One ai-serve per user (owner 2026-12-08): ours didn't come up because another installation runs -- say so and
    /// offer to stop that one (with its apps and models) and start this one.
    func offerReplaceOther() {
        guard !snap.up, pending == nil, let other = otherAiServe() else { return }
        let (folder, port) = other
        let alert = NSAlert()
        alert.messageText = t("Another ai-serve runs on this Mac", "Ein anderes ai-serve läuft auf diesem Mac")
        alert.informativeText = t("In the folder \(folder) (port \(port)). Only one can run at a time. Stop that one, with its apps and models, and start this one?",
                                  "Im Ordner \(folder) (Port \(port)). Es kann nur eines laufen. Das andere mit seinen Apps und Modellen beenden und dieses starten?")
        alert.addButton(withTitle: t("Stop it and start this one", "Beenden und dieses starten"))
        alert.addButton(withTitle: t("Not now", "Nicht jetzt"))
        NSApp.activate(ignoringOtherApps: true)
        if alert.runModal() == .alertFirstButtonReturn {
            cli(["start", "-d", "--open", "--replace-other"], t("ai-serve is starting …", "ai-serve startet …"))
        }
    }

    func tellUpdated() {
        let mark = home.appendingPathComponent(".just-updated")
        guard FileManager.default.fileExists(atPath: mark.path) else { return }
        try? FileManager.default.removeItem(at: mark)
        let alert = NSAlert()
        alert.messageText = t("ai-serve was updated to version \(appVersion).", "ai-serve wurde auf Version \(appVersion) aktualisiert.")
        alert.informativeText = t("Models and settings stayed.", "Modelle und Einstellungen sind geblieben.")
        alert.addButton(withTitle: "OK")
        NSApp.activate(ignoringOtherApps: true)
        alert.runModal()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if setupPage() != nil { openSetup() } else { openDashboard() }
        return false
    }

    func refresh() {
        snapshot(on: .main) { [weak self] s in
            self?.snap = s
            self?.show()
        }
        fetchJSON("api/notices") { v in
            DispatchQueue.main.async { [weak self] in
                guard let self = self else { return }
                guard let got = parse(notices: v) else { self.notices = []; self.show(); return }
                self.notices = got.1
                // several new at once: one notification saying how many (never a burst; backend/notice_rules.py collapse)
                let fresh = self.shown.fresh(got.0, got.1)
                if fresh.count == 1 {
                    self.notifier.post(fresh[0])
                } else if fresh.count > 1 {
                    self.notifier.post(Notice(id: fresh.map { $0.id }.max() ?? 0, source: "ai-serve", kind: "needs_you",
                                              text: t("\(fresh.count) new notices -- open ai-serve to see them",
                                                      "\(fresh.count) neue Hinweise -- ai-serve öffnen, um sie zu sehen"),
                                              notify: true, allowed: true))
                }
                self.show()
            }
        }
    }

    func show() {
        guard let button = item.button else { return }
        if setupPage() != nil {
            button.appearsDisabled = false
            button.title = button.image == nil ? "ai" : ""
            button.toolTip = settingUp.joined(separator: "\n")
            return
        }
        button.appearsDisabled = !snap.up && pending == nil
        let waiting = notices.filter { $0.allowed }.count
        var title = waiting > 0 ? " \(waiting)" : ""          // things waiting for the person, next to the icon
        if snap.generating {
            title += snap.tps > 0 ? String(format: " %.0f t/s", snap.tps) : " …"
        }
        button.title = title.isEmpty && button.image == nil ? "ai" : title
        button.toolTip = (lines(snap, pending: pending) + noticeLines(notices)).joined(separator: "\n")
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        if setupPage() != nil {   // the setup runs: no start or stop now, only its page
            for (n, line) in settingUp.enumerated() {
                let mi = NSMenuItem(title: line, action: nil, keyEquivalent: "")
                mi.isEnabled = false
                if n == 0 { mi.attributedTitle = NSAttributedString(string: line, attributes: [.font: NSFont.boldSystemFont(ofSize: 0)]) }
                menu.addItem(mi)
            }
            menu.addItem(.separator())
            add(t("Open the setup page", "Einrichtungsseite öffnen"), #selector(openSetup), enabled: true)
            menu.addItem(.separator())
            add(t("Hide this icon", "Dieses Symbol ausblenden"), #selector(quit), enabled: true)
            return
        }
        for (n, line) in lines(snap, pending: pending).enumerated() {
            let mi = NSMenuItem(title: line, action: nil, keyEquivalent: "")
            mi.isEnabled = false
            if n == 0 { mi.attributedTitle = NSAttributedString(string: line, attributes: [.font: NSFont.boldSystemFont(ofSize: 0)]) }
            menu.addItem(mi)
        }
        let waiting = noticeLines(notices)
        if !waiting.isEmpty {
            menu.addItem(.separator())
            let head = NSMenuItem(title: t("Notices", "Hinweise"), action: nil, keyEquivalent: "")
            head.isEnabled = false
            menu.addItem(head)
            for line in waiting { add(line, #selector(openDashboard), enabled: true) }   // a click: the dashboard
        }
        menu.addItem(.separator())
        add(t("Open dashboard", "Dashboard öffnen"), #selector(openDashboard), enabled: pending == nil)
        if snap.up {
            // "beenden" read as "end the whole app, icon included"; this only pauses the gateway (owner's Mac test)
            add(t("Pause ai-serve", "ai-serve anhalten"), #selector(stopServe), enabled: pending == nil)
        } else {
            add(t("Start ai-serve", "ai-serve starten"), #selector(startServe), enabled: pending == nil)
        }
        menu.addItem(.separator())
        add(t("Hide this icon", "Dieses Symbol ausblenden"), #selector(quit), enabled: true)
        add(t("Quit ai-serve", "ai-serve beenden"), #selector(quitAll), enabled: pending == nil)
    }

    func add(_ title: String, _ action: Selector, enabled: Bool) {
        let mi = NSMenuItem(title: title, action: action, keyEquivalent: "")
        mi.target = self
        mi.isEnabled = enabled
        menu.addItem(mi)
    }

    @objc func openDashboard() {
        if snap.up {
            NSWorkspace.shared.open(URL(string: "http://localhost:\(port)/")!)
        } else if pending == nil {
            cli(["start", "-d", "--open"], t("ai-serve is starting …", "ai-serve startet …"))
        }
    }

    @objc func openSetup() {
        if let url = setupPage() { NSWorkspace.shared.open(url) }
    }

    @objc func startServe() {
        if otherAiServe() != nil { offerReplaceOther(); return }
        cli(["start", "-d"], t("ai-serve is starting …", "ai-serve startet …"))
    }

    @objc func stopServe() { cli(["stop"], t("ai-serve is pausing …", "ai-serve wird angehalten …")) }

    @objc func quit() { NSApp.terminate(nil) }

    /// the gateway paused, then the icon gone: everything of ai-serve ends
    @objc func quitAll() {
        // --all: its apps and models too (owner's Mac test: Whisper and Iris ran on); with the gateway paused, stop
        // --all brings it up for a moment to reach them
        cli(["stop", "--all"], t("ai-serve is stopping …", "ai-serve wird beendet …")) { NSApp.terminate(nil) }
    }

    /// ./ai-serve <args> in ai-serve's folder, its output into logs/app.log
    func cli(_ args: [String], _ note: String, then: (() -> Void)? = nil) {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/bash")
        p.arguments = [home.appendingPathComponent("ai-serve").path] + args
        p.currentDirectoryURL = home
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + (env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin")
        env["AI_SERVE_UV"] = home.appendingPathComponent("bin/uv").path
        p.environment = env
        if let log = FileHandle(forWritingAtPath: home.appendingPathComponent("logs/app.log").path) {
            log.seekToEndOfFile()
            p.standardOutput = log
            p.standardError = log
        }
        p.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async {
                self?.pending = nil
                self?.refresh()
                then?()
            }
        }
        do {
            try p.run()
            pending = note
        } catch {
            pending = nil
        }
        show()
    }
}

// into logs/app.log, as the launcher's lines (in alpha.5 this program's lines went nowhere: no "visible yes/no")
if ProcessInfo.processInfo.environment["AI_SERVE_APP_LOG_TO_TERMINAL"] == nil {
    let logs = home.appendingPathComponent("logs")
    try? FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
    freopen(logs.appendingPathComponent("app.log").path, "a", stdout)
    freopen(logs.appendingPathComponent("app.log").path, "a", stderr)
}
setvbuf(stdout, nil, _IOLBF, 0)   // line by line, not when the buffer happens to fill
// for everything started from here -- the launcher, and ./ai-serve start from the menu, which the launcher's own
// exports don't reach: models stay in ai-serve's folder, and the dashboard knows it runs from the Mac app
setenv("AI_SERVE_PACKAGE", "mac-app", 1)
setenv("HF_HOME", ProcessInfo.processInfo.environment["HF_HOME"] ?? home.appendingPathComponent("cache/huggingface").path, 1)
setenv("TORCH_HOME", ProcessInfo.processInfo.environment["TORCH_HOME"] ?? home.appendingPathComponent("cache/torch").path, 1)
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
if !onlyOne() {
    // ai-serve runs already (maybe from another copy of the app). This app brings other code: an update, asked for.
    // Else: its page, and this one ends.
    let launching = !CommandLine.arguments.contains("--no-launch")
    if !(launching && replaceRunning()) {
        print("menu bar icon: another one runs for \(home.path) -- opening its page, this one ends")
        if launching {
            if let url = setupPage() { NSWorkspace.shared.open(url) } else { runCLI(["start", "-d", "--open"]) }
        }
        exit(0)
    }
}
if !CommandLine.arguments.contains("--no-launch") && offerMove() { exit(0) }
let delegate = AppDelegate()
app.delegate = delegate
// stopped from outside (a test, `kill`): the launcher is told too, so the setup page withdraws its address
signal(SIGTERM, SIG_IGN)
let onTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
onTerm.setEventHandler {
    if let p = delegate.launcher, p.isRunning { p.terminate() }
    exit(0)
}
onTerm.resume()
if !CommandLine.arguments.contains("--no-launch") { delegate.startLauncher() }
app.run()

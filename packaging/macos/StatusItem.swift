// ai-serve.app's own program (Contents/MacOS/ai-serve) and its icon in the macOS menu bar (owner 2026-12-08: a short
// status, up with the other small icons). It starts the app's launcher (packaging/macos/launcher, as
// Contents/MacOS/ai-serve-launch) as its child: the launcher copies ai-serve into its folder, shows the setup page or
// starts ai-serve. (Until alpha.4 the launcher exec'd into this program -- and then macOS showed no icon, owner's Mac
// test 2026-12-08, 5 of 5 starts.) Opening ai-serve again (Finder, Launchpad) opens the setup page or the dashboard
// here. It reads ai-serve's /api/status and /api/gpu/status from 127.0.0.1 every 5 s and runs `./ai-serve start|stop`
// when asked; it holds no secrets.
//
//   ai-serve [--home <dir>] [--once] [--no-launch]   --once: print the status lines and end (no menu bar; for CI)
//                                                    --no-launch: the icon only, no launcher (for CI)
//
// Built by packaging/build_dmg.py with swiftc (macOS only): no package, no dependencies beyond AppKit.
import AppKit
import Foundation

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

if CommandLine.arguments.contains("--once") {
    let done = DispatchSemaphore(value: 0)
    snapshot(on: .global()) { s in
        print("\(base) (\(home.path))")
        (setupPage() != nil ? settingUp : lines(s, pending: nil)).forEach { print($0) }
        done.signal()
    }
    done.wait()
    exit(0)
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
    alert.informativeText = t("It runs from here: \(here)\n\nIn Applications it can be found again, and macOS asks only once.",
                              "Es läuft gerade von hier: \(here)\n\nIn „Programme“ findet man es wieder, und macOS fragt nur einmal nach.")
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
    print("moved to \(dest.path) -- opening that one")
    if lockFD >= 0 { close(lockFD); lockFD = -1 }   // the moved one takes the lock
    let done = DispatchSemaphore(value: 0)
    NSWorkspace.shared.openApplication(at: dest, configuration: NSWorkspace.OpenConfiguration()) { _, _ in done.signal() }
    _ = done.wait(timeout: .now() + 10)
    return true
}

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    let menu = NSMenu()
    var snap = Snapshot()
    var pending: String?   // a start/stop that runs right now
    var timer: Timer?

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
            }
        }
        do { try p.run(); launcher = p } catch { print("launcher didn't start: \(error)") }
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
        if snap.generating {
            button.title = snap.tps > 0 ? String(format: " %.0f t/s", snap.tps) : " …"
        } else {
            button.title = button.image == nil ? "ai" : ""
        }
        button.toolTip = lines(snap, pending: pending).joined(separator: "\n")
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

    @objc func startServe() { cli(["start", "-d"], t("ai-serve is starting …", "ai-serve startet …")) }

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
if !onlyOne() {
    // ai-serve runs already (maybe from another copy of the app): its page, then this one ends
    print("menu bar icon: another one runs for \(home.path) -- opening its page, this one ends")
    if !CommandLine.arguments.contains("--no-launch") {
        if let url = setupPage() { NSWorkspace.shared.open(url) } else { runCLI(["start", "-d", "--open"]) }
    }
    exit(0)
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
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

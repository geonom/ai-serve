"""What the pages learn about plugins that are loading a model (GET /sw/loading): only names, capabilities and the
`loading` field of the gateway's /api/plugins -- never its workers, facts, ports or anything else in a status."""
import unittest

from playground.loading import summary


def plugin(**kw):
    p = {"id": "stt-serve", "name": "Speech to text", "port": 8060, "running": True,
         "capabilities": {"stt": {"gpu": "shared", "endpoints": ["status"]}},
         "status": {"busy": True, "workers": [{"id": "w", "pid": 1}], "facts": [{"label": "dir", "value": "/home/x"}],
                    "loading": {"what": "WhisperX medium", "done_mb": 897.4, "total_mb": 1500, "since_s": 12.5,
                                "message": "downloading"}}}
    p.update(kw)
    return p


class TestSummary(unittest.TestCase):
    def test_keeps_only_names_capabilities_and_loading(self):
        got = summary({"plugins": [plugin()]})
        self.assertEqual(got, {"plugins": [{
            "id": "stt-serve", "name": "Speech to text", "capabilities": ["stt"], "running": True,
            "loading": {"what": "WhisperX medium", "done_mb": 897.4, "total_mb": 1500.0, "since_s": 12.5,
                        "message": "downloading"}}]})

    def test_no_loading_is_null(self):
        p = plugin()
        p["status"].pop("loading")
        self.assertIsNone(summary({"plugins": [p]})["plugins"][0]["loading"])
        self.assertIsNone(summary({"plugins": [plugin(status=None)]})["plugins"][0]["loading"])
        self.assertIsNone(summary({"plugins": [plugin(status={"loading": None})]})["plugins"][0]["loading"])

    def test_odd_values_are_dropped_not_passed_on(self):
        got = summary({"plugins": [plugin(status={"loading": {"what": 5, "done_mb": -3, "total_mb": "lots",
                                                              "since_s": True, "message": ["x"], "path": "/secret"}})]})
        self.assertEqual(got["plugins"][0]["loading"], {"what": "", "done_mb": None, "total_mb": None,
                                                        "since_s": None, "message": ""})

    def test_long_texts_are_cut(self):
        got = summary({"plugins": [plugin(status={"loading": {"what": "a" * 999, "message": "b" * 999}})]})
        self.assertEqual(len(got["plugins"][0]["loading"]["what"]), 200)
        self.assertEqual(len(got["plugins"][0]["loading"]["message"]), 300)

    def test_a_broken_answer_is_an_empty_list(self):
        for bad in (None, [], "x", {"plugins": "x"}, {"plugins": [None, 3, {"name": "no id"}]}):
            self.assertEqual(summary(bad), {"plugins": []}, bad)


if __name__ == "__main__":
    unittest.main()

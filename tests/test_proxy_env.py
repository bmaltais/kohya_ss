"""Regression for #2399: the GUI must start when HTTP(S)_PROXY lacks a localhost exclusion.

Gradio probes its own local URL through httpx, which honours the proxy
variables, so the probe fails and launch() asks for --share. The launcher
adds the local hosts to NO_PROXY, but only when a proxy is configured.
"""

import unittest

from kohya_gui.common_gui import ensure_local_bypasses_proxy

LOCAL = ["localhost", "127.0.0.1", "::1"]


def _entries(env, key):
    return [h for h in env[key].split(",") if h]


class TestEnsureLocalBypassesProxy(unittest.TestCase):
    def test_no_proxy_leaves_env_untouched(self):
        env = {"PATH": "/bin"}
        ensure_local_bypasses_proxy(environ=env)
        self.assertEqual(env, {"PATH": "/bin"})

    def test_lone_no_proxy_is_not_created_or_changed(self):
        env = {"NO_PROXY": "example.com"}
        ensure_local_bypasses_proxy(environ=env)
        self.assertEqual(env, {"NO_PROXY": "example.com"})

    def test_proxy_set_adds_local_hosts(self):
        for proxy_var in (
            "HTTP_PROXY",
            "http_proxy",
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
        ):
            env = {proxy_var: "http://127.0.0.1:9"}
            ensure_local_bypasses_proxy(environ=env)
            for key in ("NO_PROXY", "no_proxy"):
                self.assertEqual(_entries(env, key), LOCAL, proxy_var)

    def test_existing_entries_of_both_names_are_merged_into_both(self):
        env = {
            "HTTPS_PROXY": "http://proxy:3128",
            "NO_PROXY": "corp.example,localhost",
            "no_proxy": "10.0.0.0/8",
        }
        ensure_local_bypasses_proxy(environ=env)
        expected = ["corp.example", "localhost", "10.0.0.0/8", "127.0.0.1", "::1"]
        self.assertEqual(_entries(env, "NO_PROXY"), expected)
        self.assertEqual(_entries(env, "no_proxy"), expected)

    def test_only_upper_case_no_proxy_is_kept_in_lower_case(self):
        # The lowercase name wins in urllib/httpx, so it must not drop these.
        env = {"HTTP_PROXY": "http://proxy:3128", "NO_PROXY": "internal.corp"}
        ensure_local_bypasses_proxy(environ=env)
        self.assertEqual(_entries(env, "no_proxy"), ["internal.corp"] + LOCAL)
        self.assertEqual(env["NO_PROXY"], env["no_proxy"])

    def test_specific_listen_host_is_added(self):
        env = {"HTTP_PROXY": "http://proxy:3128"}
        ensure_local_bypasses_proxy("192.168.1.5", environ=env)
        self.assertEqual(_entries(env, "NO_PROXY"), LOCAL + ["192.168.1.5"])

    def test_wildcard_and_local_listen_hosts_are_not_added_twice(self):
        for listen in (None, "", "0.0.0.0", "::", "127.0.0.1", "localhost"):
            env = {"HTTP_PROXY": "http://proxy:3128"}
            ensure_local_bypasses_proxy(listen, environ=env)
            self.assertEqual(_entries(env, "NO_PROXY"), LOCAL, listen)

    def test_defaults_to_os_environ(self):
        from unittest.mock import patch

        with patch.dict(
            "os.environ", {"HTTP_PROXY": "http://proxy:3128"}, clear=True
        ) as env:
            ensure_local_bypasses_proxy()
            self.assertEqual(_entries(env, "NO_PROXY"), LOCAL)


if __name__ == "__main__":
    unittest.main()

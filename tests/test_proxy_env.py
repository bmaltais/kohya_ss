"""Regression for #2399: the GUI must start when HTTP(S)_PROXY lacks a localhost exclusion.

Gradio probes its own local URL through httpx, which honours the proxy
variables, so the probe fails and launch() asks for --share. The launcher
adds the local hosts to NO_PROXY, but only when a proxy is configured.

#3655: a proxy set only in the Windows registry (system settings) is the same
trap, because httpx uses it for 127.0.0.1 too. The launcher exports it to the
environment, with the ProxyOverride exclusions, before adding the local hosts.
"""

import unittest

import httpx
from httpx._utils import URLPattern

from kohya_gui.common_gui import ensure_local_bypasses_proxy

LOCAL = ["localhost", "127.0.0.1", "::1"]
NO_REGISTRY = lambda: ({}, "")
PROXY = "http://proxy:8080"
REGISTRY = {"http": PROXY, "https": PROXY}


def _entries(env, key):
    return [h for h in env[key].split(",") if h]


class TestEnsureLocalBypassesProxy(unittest.TestCase):
    def test_no_proxy_leaves_env_untouched(self):
        env = {"PATH": "/bin"}
        ensure_local_bypasses_proxy(environ=env, registry=NO_REGISTRY)
        self.assertEqual(env, {"PATH": "/bin"})

    def test_lone_no_proxy_is_not_created_or_changed(self):
        env = {"NO_PROXY": "example.com"}
        ensure_local_bypasses_proxy(environ=env, registry=NO_REGISTRY)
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
            ensure_local_bypasses_proxy(environ=env, registry=NO_REGISTRY)
            for key in ("NO_PROXY", "no_proxy"):
                self.assertEqual(_entries(env, key), LOCAL, proxy_var)

    def test_existing_entries_of_both_names_are_merged_into_both(self):
        env = {
            "HTTPS_PROXY": "http://proxy:3128",
            "NO_PROXY": "corp.example,localhost",
            "no_proxy": "10.0.0.0/8",
        }
        ensure_local_bypasses_proxy(environ=env, registry=NO_REGISTRY)
        expected = ["corp.example", "localhost", "10.0.0.0/8", "127.0.0.1", "::1"]
        self.assertEqual(_entries(env, "NO_PROXY"), expected)
        self.assertEqual(_entries(env, "no_proxy"), expected)

    def test_only_upper_case_no_proxy_is_kept_in_lower_case(self):
        # The lowercase name wins in urllib/httpx, so it must not drop these.
        env = {"HTTP_PROXY": "http://proxy:3128", "NO_PROXY": "internal.corp"}
        ensure_local_bypasses_proxy(environ=env, registry=NO_REGISTRY)
        self.assertEqual(_entries(env, "no_proxy"), ["internal.corp"] + LOCAL)
        self.assertEqual(env["NO_PROXY"], env["no_proxy"])

    def test_specific_listen_host_is_added(self):
        env = {"HTTP_PROXY": "http://proxy:3128"}
        ensure_local_bypasses_proxy("192.168.1.5", environ=env, registry=NO_REGISTRY)
        self.assertEqual(_entries(env, "NO_PROXY"), LOCAL + ["192.168.1.5"])

    def test_wildcard_and_local_listen_hosts_are_not_added_twice(self):
        for listen in (None, "", "0.0.0.0", "::", "127.0.0.1", "localhost"):
            env = {"HTTP_PROXY": "http://proxy:3128"}
            ensure_local_bypasses_proxy(listen, environ=env, registry=NO_REGISTRY)
            self.assertEqual(_entries(env, "NO_PROXY"), LOCAL, listen)

    def test_defaults_to_os_environ(self):
        from unittest.mock import patch

        with patch.dict(
            "os.environ", {"HTTP_PROXY": "http://proxy:3128"}, clear=True
        ) as env:
            ensure_local_bypasses_proxy(registry=NO_REGISTRY)
            self.assertEqual(_entries(env, "NO_PROXY"), LOCAL)


class TestRegistryProxy(unittest.TestCase):
    """#3655: proxy only in the Windows registry, nothing in the environment."""

    def _run(self, registry=None, env=None, listen=None):
        env = {} if env is None else env
        reads = []

        def read():
            reads.append(1)
            return registry or ({}, "")

        ensure_local_bypasses_proxy(listen, environ=env, registry=read)
        return env, reads

    def test_registry_proxies_and_override_are_exported(self):
        env, _ = self._run((REGISTRY, "<local>;*.corp.example"))
        self.assertEqual(env["HTTP_PROXY"], PROXY)
        self.assertEqual(env["HTTPS_PROXY"], PROXY)
        self.assertNotIn("ALL_PROXY", env)
        for key in ("NO_PROXY", "no_proxy"):
            self.assertEqual(_entries(env, key), LOCAL + [".corp.example"])

    def test_all_protocol_entry_goes_to_all_proxy(self):
        env, _ = self._run(({"all": "socks5://s:1080"}, ""))
        self.assertEqual(env["ALL_PROXY"], "socks5://s:1080")
        self.assertEqual(_entries(env, "NO_PROXY"), LOCAL)

    def test_override_wildcards_are_translated_or_dropped(self):
        env, _ = self._run((REGISTRY, "*.corp;*intra.net; 10.*;<local>;;host.lan;*"))
        self.assertEqual(
            _entries(env, "NO_PROXY"), LOCAL + [".corp", "intra.net", "host.lan"]
        )

    def test_listen_host_is_added_after_registry_entries(self):
        env, _ = self._run((REGISTRY, "*.corp"), listen="192.168.1.5")
        self.assertEqual(_entries(env, "NO_PROXY"), LOCAL + [".corp", "192.168.1.5"])

    def test_httpx_sends_local_direct_and_external_through_proxy(self):
        from unittest.mock import patch

        with patch.dict("os.environ", {}, clear=True) as env:
            ensure_local_bypasses_proxy(
                registry=lambda: (REGISTRY, "<local>;*.corp.example")
            )
            mounts = httpx._utils.get_environment_proxies()
            self.assertEqual(env["HTTP_PROXY"], PROXY)

        def route(url):
            # httpx picks the longest matching pattern; a None value is "direct".
            matches = [
                (p, v)
                for p, v in mounts.items()
                if URLPattern(p).matches(httpx.URL(url))
            ]
            return max(matches, key=lambda m: len(m[0]))[1] if matches else None

        self.assertIsNone(route("http://127.0.0.1:7860"))
        self.assertIsNone(route("http://localhost:7860"))
        self.assertIsNone(route("https://git.corp.example/x"))
        self.assertEqual(route("https://huggingface.co/x"), PROXY)

    def test_no_registry_proxy_changes_nothing(self):
        for registry in (None, ({}, "<local>;*.corp"), ({"http": ""}, "*.corp")):
            env, _ = self._run(registry, env={"PATH": "/bin"})
            self.assertEqual(env, {"PATH": "/bin"})

    def test_env_proxy_wins_and_registry_is_not_read(self):
        env, reads = self._run(
            (REGISTRY, "*.corp"), env={"HTTPS_PROXY": "http://envproxy:3128"}
        )
        self.assertEqual(reads, [])
        self.assertEqual(env["HTTPS_PROXY"], "http://envproxy:3128")
        self.assertNotIn("HTTP_PROXY", env)
        self.assertEqual(_entries(env, "NO_PROXY"), LOCAL)


class TestRestore(unittest.TestCase):
    """The bypass only has to last through launch(): after it the process keeps
    the user's own proxy settings, so urllib/httpx apply the registry's
    ProxyOverride (with its `<local>` rule) themselves (#3662 review)."""

    def test_restore_puts_back_the_original_environment(self):
        start = {"PATH": "/bin", "no_proxy": "example.com", "ALL_PROXY": "socks5://s:1"}
        env = dict(start)
        restore = ensure_local_bypasses_proxy(
            "192.168.1.5", environ=env, registry=NO_REGISTRY
        )
        self.assertIn("localhost", env["NO_PROXY"])
        restore()
        self.assertEqual(env, start)

    def test_restore_removes_exported_registry_proxies(self):
        env = {"PATH": "/bin"}
        restore = ensure_local_bypasses_proxy(
            environ=env, registry=lambda: (REGISTRY, "<local>;*.corp")
        )
        self.assertEqual(env["HTTP_PROXY"], PROXY)
        restore()
        self.assertEqual(env, {"PATH": "/bin"})
        restore()  # calling it twice is harmless
        self.assertEqual(env, {"PATH": "/bin"})

    def test_restore_when_nothing_was_changed_is_a_no_op(self):
        env = {"PATH": "/bin"}
        ensure_local_bypasses_proxy(environ=env, registry=NO_REGISTRY)()
        self.assertEqual(env, {"PATH": "/bin"})


if __name__ == "__main__":
    unittest.main()

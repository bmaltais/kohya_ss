"""Write TOML so it reads back as it was written.

The `toml` package's own string writer breaks a backslash followed by `x`
(`C:\\xampp\\images` becomes an escape its reader refuses). A JSON string is a
valid TOML basic string, so strings are written that way.
"""

import json

import toml


class _Encoder(toml.TomlEncoder):
    def __init__(self, _dict=dict, preserve=False):
        super().__init__(_dict, preserve)
        self.dump_funcs[str] = lambda text: json.dumps(text, ensure_ascii=False)


def dump_toml(data: dict, file) -> None:
    toml.dump(data, file, encoder=_Encoder())

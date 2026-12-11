# Security Policy

## Supported Versions

Only the latest release and the `dev` branch receive security fixes.

## Reporting a Vulnerability

Use the private reporting form: <https://github.com/bmaltais/kohya_ss/security/advisories/new>. Do not open a public issue for a vulnerability.

## Running the GUI safely

`--listen` with a non-local address and `--share` make the GUI reachable from other machines. Always pass `--username` and `--password` when you use them. See [Security: set a username and password](README.md#security-set-a-username-and-password).

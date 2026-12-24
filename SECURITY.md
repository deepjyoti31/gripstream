# Security policy

## Reporting a problem

Please do not open a public issue. Use the
[private report form](https://github.com/deepjyoti31/gripstream/security/advisories/new), which only the maintainers can read. Describe what
an attacker could do, the version, and the steps to reproduce it.

The conversation continues in that report. There is no guaranteed response time.

## Supported versions

Fixes go into the newest release. Please check that the problem is still there in it.

## Worth knowing

- `gripstream review` listens on this machine only, unless you choose another address. For several
  people, use `--team` (accounts) or `gripstream serve` (single sign-on).
- The checksums in `.gsx` files find accidental damage. They do not prove who made a file.
- Options that take a Python file, such as `--policy FILE.py:FACTORY`, run that file. Only use code
  you trust.

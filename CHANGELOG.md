# Changelog

Versions follow [Semantic Versioning](https://semver.org). Before 1.0, minor versions may change the API.

## 0.1.0 - unreleased

First version.

- `used()` counts costs that are not tokens, such as seconds, characters and images. List prices of common services are built in.
- `surefoot prices` prints all known prices.
- Tools from outside: `MCP()`, `from_openapi()` and `from_langchain()`, with `surefoot tools` and `surefoot lock`.
- `surefoot login` for MCP servers that need a login in the browser, stored encrypted, and forms for servers that ask questions.
- `surefoot serve --mcp` lets other programs use your agents.

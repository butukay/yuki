# Security and privacy

## Reporting a problem

If the repository's **Security** tab offers private vulnerability reporting, use it for reports that could expose someone’s data or account. Otherwise, contact a maintainer privately or open an issue asking for a private contact channel. Keep sensitive details out of public issues.

Include the Yuki version or commit, operating system, affected connector or tool, and steps to reproduce in a fresh workspace with synthetic data. If a credential was exposed, revoke it at its provider.

## Running a personal agent

- Keep `.env`, local TOML profiles and `data/` private. The workspace can contain conversation history, notes, attachments, Telegram sessions and OAuth credentials. Protect backups the same way.
- Use an explicit Telegram allowlist. With an unconfigured bot allowlist, the first sender can become the primary user for the session.
- Bind the push listener to loopback where possible. Set `YUKI_PUSH_KEY` for shared machines, proxies and container deployments.
- Review MCP tools and custom connectors before enabling them. A local connector runs Python code in Yuki’s process. A stdio server runs as a subprocess. Keep background access limited to tools you want the agent to use independently.
- Choose providers with the data flow in mind. The model receives conversation context, and remote tools receive call arguments. Treat content from tools and webhooks as untrusted.
- Review output before sharing it. Status snapshots, debug logs and exception messages can contain personal details, prompts or service URLs. Use a disposable workspace for screenshots and bug reports.

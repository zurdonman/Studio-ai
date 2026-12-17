# Conectores MCP para dsh (DeepSeek Harness)

Paquete para que los agentes de Brian implementen en dsh los equivalentes públicos de los conectores que Muse usa (correo, Drive, calendario, GitHub, archivos, web, memoria, navegador). Las skills ya están en `skills-muse/` de este repo; esto es la otra mitad: las herramientas (servidores MCP). Sin credenciales reales: solo placeholders.

## Cómo se añade un servidor MCP a dsh
dsh monta un cliente MCP por servidor. Dos vías: archivo `~/.dsh/mcp.json` formato `mcpServers` con plugin `dsh-mcp-json` (`dsh plugin --profile web add github:caopu16/dsh-mcp-json`), o gestor visual `@fishlikewater/dsh-mcp-manager` que persiste en `mcp.servers` de `~/.dsh/settings.yaml` con referencias `env:`/`cred:`. Ejemplo en `mcp.json.ejemplo`. Cada herramienta consume contexto: empieza con filesystem + fetch + github.

## Servidores verificados (2026-12-17)
Referencia oficial https://github.com/modelcontextprotocol/servers : Filesystem `npx -y @modelcontextprotocol/server-filesystem /ruta`, Fetch `uvx mcp-server-fetch`, Git `uvx mcp-server-git --repository /ruta`, Memory `npx -y @modelcontextprotocol/server-memory`, Sequential Thinking, Time `uvx mcp-server-time`.
GitHub oficial: remoto https://api.githubcopilot.com/mcp/ o Docker ghcr.io/github/github-mcp-server, modo solo-lectura por defecto.
Playwright MCP de Microsoft: `npx @playwright/mcp@latest --isolated`.
Google Workspace (sin oficial abierto para cuentas personales): taylorwilsdon/google_workspace_mcp (PyPI workspace-mcp), greatliontech/google-mcp, quinnjr/google-mcp. Todos exigen cliente OAuth propio creado por Brian.

## Seguridad
Nunca tokens ni credentials.json en el repo. OAuth mínimo alcance, solo-lectura primero. Filesystem solo carpetas concretas. Revisar código comunitario antes de instalar. No usar ni mover la cuenta de Google brianpili2xbox@gmail.com de Brian para ningún conector ni login.

## Qué NO se traspasa tal cual
Conectores propietarios de Muse con OAuth de Meta, acceso al teléfono de Brian (alternativa: exportar a archivos + Filesystem o app puente Android), memoria personal de Muse (equivalente: Memory MCP o Markdown), navegador con sesiones iniciadas.

## Orden recomendado
1. Filesystem + Fetch + Memory. 2. Git + GitHub solo-lectura. 3. Playwright aislado. 4. Google Workspace con OAuth propio cuando Brian lo apruebe.

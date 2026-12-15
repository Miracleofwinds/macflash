/**
 * MacFlash Fail-Closed Permission Guard for Pi (@earendil-works/pi-coding-agent)
 *
 * Security policy (deny-first, fail-closed):
 * 1. Sensitive paths (~/.ssh, ~/.aws, ~/.gnupg, ~/.kube, ~/.pi/agent/*, .env*, *.pem, *.key,
 *    /etc, /System, /Library, /private/etc) are HARD BLOCKED for read, write, edit, and bash.
 * 2. Workspace confinement:
 *    - read inside cwd (excluding sensitive paths) is allowed; read outside cwd requires UI confirm
 *      (and is BLOCKED in non-interactive -p mode).
 *    - write / edit inside cwd requires UI confirm (BLOCKED in -p mode unless
 *      MACFLASH_PI_ALLOW_WORKSPACE_WRITE=1); outside cwd is HARD BLOCKED in -p mode and warns in UI.
 * 3. Bash gate:
 *    - Destructive/privileged/shell-escape commands are HARD BLOCKED even in interactive UI.
 *    - Pure read-only inspection commands (no pipes/chaining/redirects/subshells) are auto-allowed.
 *    - All other bash commands require interactive UI confirmation (FAIL-CLOSED in -p mode).
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

const HOME = os.homedir();

const SENSITIVE_DIR_PREFIXES = [
	path.join(HOME, ".ssh"),
	path.join(HOME, ".aws"),
	path.join(HOME, ".gnupg"),
	path.join(HOME, ".kube"),
	path.join(HOME, ".config", "gh"),
	path.join(HOME, ".pi", "agent"),
	"/etc",
	"/private/etc",
	"/System",
	"/Library",
	"/var/root",
];

const SENSITIVE_FILES = new Set([
	path.join(HOME, ".netrc"),
	path.join(HOME, ".npmrc"),
	path.join(HOME, ".pypirc"),
	path.join(HOME, ".git-credentials"),
	path.join(HOME, ".zsh_history"),
	path.join(HOME, ".bash_history"),
]);

const SENSITIVE_BASENAME_RE =
	/^(\.env(\..+)?|id_rsa(\.pub)?|id_ed25519(\.pub)?|id_ecdsa(\.pub)?|credentials(\.json)?|.*\.pem|.*\.key|.*\.p12|.*\.pfx|.*\.kdbx)$/i;

const HARD_DENY_BASH_PATTERNS: Array<{ re: RegExp; label: string }> = [
	{ re: /\bsudo\b/i, label: "privilege escalation (sudo)" },
	{ re: /\b(su|doas)\b/i, label: "privilege escalation (su/doas)" },
	{ re: /\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\b/i, label: "destructive rm (-r/-f)" },
	{ re: /\brm\s+--(?:recursive|force)\b/i, label: "destructive rm (--recursive/--force)" },
	{ re: /\b(mkfs|fdisk|diskutil|dd\s+if=|shutdown|reboot|halt|launchctl|osascript|dscl|security\s+find)\b/i, label: "system administration / destructive command" },
	{ re: /\b(chmod|chown)\b.*(\b777\b|-R)/i, label: "unsafe chmod/chown" },
	{ re: /\bgit\s+(push\s+.*(-f|--force)|reset\s+--hard|clean\s+-[a-zA-Z]*f)/i, label: "destructive git operation" },
	{ re: /\b(curl|wget)\b.*\|\s*(sh|bash|zsh|python|node)/i, label: "remote pipe-to-shell execution" },
	{ re: /\b(nc|ncat|netcat)\b/i, label: "raw network socket tool" },
	{ re: /\b(eval|exec)\s+/i, label: "dynamic shell eval/exec" },
	{ re: /\b(sh|bash|zsh)\s+-c\b/i, label: "nested subshell execution" },
	{ re: /\b(python3?|node|perl|ruby)\s+-[ce]\b/i, label: "inline interpreter execution" },
	{ re: /(^|[\s"'=:])(~\/\.ssh|~\/\.aws|~\/\.gnupg|~\/\.kube|~\/\.pi|~\/\.netrc|~\/\.npmrc|\/etc\/|\/private\/etc\/|\/System\/|\.env\b)/i, label: "sensitive path access in bash" },
];

const SHELL_META_RE = /[;&|><`\n\r]|\$\(|\$\{/;

const SAFE_READONLY_BASH_RE =
	/^(pwd|ls|cat|head|tail|wc|grep|rg|find|uname|which|stat|file|du|df|date|git\s+(status|diff|log|branch|show|rev-parse)|node\s+-v|npm\s+-v|python3\s+--version)(\s|$)/;

function expandTilde(p: string): string {
	if (p === "~") return HOME;
	if (p.startsWith("~/")) return path.join(HOME, p.slice(2));
	return p;
}

function canonicalize(cwd: string, rawPath: string): string {
	const expanded = expandTilde(rawPath.trim());
	const abs = path.resolve(cwd, expanded);
	try {
		return fs.realpathSync(abs);
	} catch {
		// If target doesn't exist yet (e.g., write), canonicalize nearest existing parent
		try {
			const parentReal = fs.realpathSync(path.dirname(abs));
			return path.join(parentReal, path.basename(abs));
		} catch {
			return abs;
		}
	}
}

function isInsideDir(target: string, dir: string): boolean {
	const realDir = (() => {
		try {
			return fs.realpathSync(dir);
		} catch {
			return path.resolve(dir);
		}
	})();
	const rel = path.relative(realDir, target);
	return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function checkSensitivePath(resolved: string): string | null {
	for (const prefix of SENSITIVE_DIR_PREFIXES) {
		if (resolved === prefix || resolved.startsWith(prefix + path.sep)) {
			return `Access to protected directory "${prefix}" is denied`;
		}
	}
	if (SENSITIVE_FILES.has(resolved)) {
		return `Access to protected file "${resolved}" is denied`;
	}
	const base = path.basename(resolved);
	if (SENSITIVE_BASENAME_RE.test(base)) {
		return `Access to sensitive file "${base}" is denied`;
	}
	if (resolved.split(path.sep).includes(".git")) {
		return `Direct modification/access inside ".git" is protected`;
	}
	return null;
}

export default function (pi: ExtensionAPI) {
	pi.on("tool_call", async (event, ctx) => {
		const tool = event.toolName;
		const input = (event.input ?? {}) as Record<string, unknown>;

		// 1. Path-based tools: read, write, edit, grep, find, ls
		if (tool === "read" || tool === "write" || tool === "edit" || tool === "grep" || tool === "find" || tool === "ls") {
			const rawPath = (typeof input.path === "string" && input.path.length > 0) ? input.path : ".";
			const resolved = canonicalize(ctx.cwd, rawPath);

			// Check sensitive paths (for .git, allow read/grep/ls inside cwd, block write/edit)
			const sensitiveReason = checkSensitivePath(resolved);
			if (sensitiveReason) {
				const isGitReadOnly = sensitiveReason.includes(".git") && (tool === "read" || tool === "grep" || tool === "find" || tool === "ls");
				if (!isGitReadOnly) {
					if (ctx.hasUI) ctx.ui.notify(`[MacFlash Guard] ${sensitiveReason}`, "warning");
					return { block: true, reason: `[MacFlash Guard] ${sensitiveReason}` };
				}
			}

			const inWorkspace = isInsideDir(resolved, ctx.cwd);

			// Read-like tools
			if (tool === "read" || tool === "grep" || tool === "find" || tool === "ls") {
				if (inWorkspace) return undefined;
				if (!ctx.hasUI) {
					return {
						block: true,
						reason: `[MacFlash Guard] ${tool} outside workspace ("${resolved}") blocked in non-interactive mode`,
					};
				}
				const choice = await ctx.ui.select(
					`⚠️ [MacFlash Guard] ${tool} outside workspace:\n\n  ${resolved}\n\nAllow?`,
					["No", "Yes"],
				);
				if (choice !== "Yes") {
					return { block: true, reason: `[MacFlash Guard] ${tool} outside workspace denied by user` };
				}
				return undefined;
			}

			// Mutating tools: write / edit
			if (!inWorkspace) {
				if (!ctx.hasUI) {
					return {
						block: true,
						reason: `[MacFlash Guard] ${tool} outside workspace ("${resolved}") is hard-blocked in non-interactive mode`,
					};
				}
				const choice = await ctx.ui.select(
					`🚨 [MacFlash Guard] ${tool.toUpperCase()} OUTSIDE WORKSPACE:\n\n  ${resolved}\n\nAllow?`,
					["No", "Yes"],
				);
				if (choice !== "Yes") {
					return { block: true, reason: `[MacFlash Guard] ${tool} outside workspace denied by user` };
				}
				return undefined;
			}

			// Inside workspace write/edit
			if (!ctx.hasUI) {
				if (process.env.MACFLASH_PI_ALLOW_WORKSPACE_WRITE === "1") {
					return undefined;
				}
				return {
					block: true,
					reason: `[MacFlash Guard] ${tool} ("${rawPath}") blocked in non-interactive mode (set MACFLASH_PI_ALLOW_WORKSPACE_WRITE=1 to permit workspace edits)`,
				};
			}
			const choice = await ctx.ui.select(
				`✏️ [MacFlash Guard] Allow ${tool} on:\n\n  ${path.relative(ctx.cwd, resolved) || rawPath}\n\nProceed?`,
				["Yes", "No"],
			);
			if (choice !== "Yes") {
				return { block: true, reason: `[MacFlash Guard] ${tool} denied by user` };
			}
			return undefined;
		}

		// 2. Shell execution tool: bash / powershell
		if (tool === "bash" || tool === "powershell") {
			const command = String(input.command ?? "").trim();
			if (!command) {
				return { block: true, reason: "[MacFlash Guard] Empty shell command blocked" };
			}

			// Hard-deny destructive / privileged / escape patterns (even in interactive UI)
			for (const rule of HARD_DENY_BASH_PATTERNS) {
				if (rule.re.test(command)) {
					if (ctx.hasUI) ctx.ui.notify(`[MacFlash Guard] Blocked ${rule.label}`, "warning");
					return { block: true, reason: `[MacFlash Guard] Hard-blocked ${rule.label}: "${command}"` };
				}
			}

			// Auto-allow strictly safe, single-command read-only inspection inside workspace
			if (!SHELL_META_RE.test(command) && !command.includes("..") && SAFE_READONLY_BASH_RE.test(command)) {
				return undefined;
			}

			// Everything else requires explicit user confirmation (fail-closed in -p mode)
			if (!ctx.hasUI) {
				return {
					block: true,
					reason: `[MacFlash Guard] Unapproved bash command blocked in non-interactive mode: "${command}"`,
				};
			}
			const choice = await ctx.ui.select(
				`⚠️ [MacFlash Guard] Run bash command?\n\n  ${command}\n\nAllow?`,
				["No", "Yes"],
			);
			if (choice !== "Yes") {
				return { block: true, reason: "[MacFlash Guard] Bash command denied by user" };
			}
			return undefined;
		}

		return undefined;
	});
}

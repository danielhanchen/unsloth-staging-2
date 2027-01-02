# Studio sandbox terminal

Studio Code requires this headless Mimir plugin. It applies Studio's permissions to a Coding conversation. It keeps Mimir's native `shell` tool, so commands keep native sessions, `inspect`, `terminate`, `timeout_seconds` and cleanup. On Linux it starts each run through Studio's sandbox launcher. Windows and macOS have no such sandbox, so an admitted command runs like one the user types. The shell remembers its last `cd`, so once an approved command has left the project, every command asks until the shell is back in it. It can also ask before native file edits.

| Studio permission | On Linux | On Windows and macOS |
| --- | --- | --- |
| Ask for approval (`ask`) | Ask for each command unless Studio's check allows it, as it does for the project's always-allowed commands. Run in the sandbox. | Ask the same way. |
| Approve for me (`auto`, default) | Ask when Studio classifies the command as risky. Run in the sandbox. | Ask the same way. |
| Run automatically (`off`) | Run without asking, in the sandbox. | Still ask about a risky command, as Chat does. Code does not offer this mode. |
| Full access (`full`) | Run without asking and outside the sandbox. | Run without asking. |

On Linux, in Plan mode Mimir can also require approval, and every command runs in the sandbox with the project read-only, including under Full access. Build mode restores the selected permission. An approval's reason says whether the command runs in the sandbox or directly on this computer. Approving a command does not widen the sandbox: a command that writes outside the project fails with `Read-only file system`, and what it writes to `/tmp` goes to the sandbox's private `/tmp`, which ends with the run.

With Ask before edits (`"edits":"ask"`), every `edit_file` and `write_file` call waits for the user's approval. The approval details carry the tool's input, so a frontend can show the edit as a diff. If the user denies it, the model's tool result reads "The user denied this tool call." The default, `"edits":"allow"`, passes every edit through unchanged, except one that names a file in a `.git` folder. That one asks unless the terminal has Full access, because Git can start programs named there and a review of the changes doesn't show it.

`{"allow_edits_until_goal_ends":true}` lets edits through without asking while the session's current goal stays active. It needs an active goal. The plugin reads the goal phase whenever an edit arrives or the permissions are read, and ends the grant once that goal is paused, blocked, complete, cleared or replaced. Choosing an `edits` setting, or sending `false`, also ends it. Commands keep their terminal mode throughout.

A call to one of Studio's MCP servers follows the permission saved for that app and tool, under the conversation's terminal mode. Before each one the plugin runs `python -I CHECK MODE` with `{"server":"...","tool":"...","arguments":{...}}` on stdin, from `UNSLOTH_CODING_MCP_PYTHON` and `UNSLOTH_CODING_MCP_CHECK`, on every platform. Exit code 0 runs the call, 10 asks and anything else refuses it. In Plan mode the plugin appends `plan` to the command. Studio requires a listed read-only tool and safe arguments even with saved permission or Full access. Servers that Studio did not provide are left alone.

The plugin saves a session's permissions in its global plugin state under the session's ID, so reopening the session restores them, also after Mimir restarts. Full access is restored too; Studio still allows it only for the owner. A session with no choice of its own gets `auto` and `allow`, and choosing those defaults again deletes its entry. An edit grant is restored only while its goal is still active, and deleting a session leaves its entry behind. A change takes effect at once even when it cannot be saved. When a session's saved permissions cannot be read, or a change cannot be saved, the next reply of the permissions command carries a `notice` sentence for the person, once; a session whose permissions cannot be read uses the defaults. The human command `/permissions` reads the permissions with an empty argument and changes them with a JSON argument such as `{"terminal":"ask"}` or `{"edits":"ask"}`, including during a run. A change applies to the next tool call: a command admitted under the previous mode is refused at launch and must be submitted again. The command displays the effective permissions as JSON, for example `{"allow_edits_until_goal_ends":false,"edits":"allow","terminal":"auto"}`.

Install the plugin in the agent directory for Studio. Headless Mimir sessions that share the directory also load it. Without a Studio to ask you can still review and change file permissions. Shell runs and changes to terminal mode are unavailable. Activation fails only when the plugin cannot register its interceptors. Without them Mimir would start shell commands directly, so a failure to add the permissions command or to identify the session leaves the plugin active and confining commands, with the defaults in force. The TUI and other plugins keep their own policies.

Studio supplies its loopback address in `UNSLOTH_CODING_TERMINAL_HOST` and a key for this process in `UNSLOTH_CODING_TERMINAL_KEY`. On Linux it adds the launcher's filename in `UNSLOTH_CODING_SANDBOX_RUNNER` and its interpreter in `UNSLOTH_CODING_SANDBOX_PYTHON`. While the installation has managed accounts, Studio refuses new shell runs before approval. Edits, history, `inspect` and `terminate` remain available. Removing the last managed account restores terminal access without restarting Code.

Before each run the plugin sends `{"mode","command","cwd"}` to `POST /api/coding/terminal/check`. The reply's `decision` is `run`, `ask` or `refuse`, with a `reason` for a refusal, and `sandbox` says whether this computer has one. A failed or unavailable check refuses the run. A sandboxed run starts as `python -I LAUNCHER MODE build|plan CHECKOUT` followed by the shell's argv, under Mimir's shell launcher contract. The launcher rechecks installation membership. A run whose admission is missing, or whose terminal mode changed since, is refused with a reason the model reads. Subagents share the same interception, so their runs follow the same permissions.

## Build and install

Run these commands from the Mimir workspace with the `wasm32-wasip2` target installed. The plugin builds against the SDK in this checkout.

```sh
cargo test --locked --manifest-path plugins/studio-sandbox-terminal/Cargo.toml
python3 plugins/build.py studio-sandbox-terminal --output target/studio-sandbox-terminal-package
mimir plugin install target/studio-sandbox-terminal-package
```

Restart the Code runtime to load the new version.

# Signing & Distribution

This page explains why Windows and macOS may show a security prompt when opening a beta installer, how to verify your download safely, and how maintainers configure code signing and in-app updater keys.

<div class="doc-notice">
  <strong>Signing vs. medical validation:</strong> Code signing verifies software publisher identity and file integrity. It does <strong>not</strong> make IINTS-AF a medical device or clinically validated software.
</div>

## For Users: Why Security Warnings Appear

Operating systems distinguish between **signed commercial releases** and **community or beta builds**:

| Platform | What triggers a warning | What removes it |
| --- | --- | --- |
| **Windows** | Installer is unsigned, or signed with a new certificate without SmartScreen reputation yet | Authenticode code-signing certificate (SHA-256 + RFC 3161 timestamp) and download reputation |
| **macOS** | Build uses an ad-hoc signature instead of Apple Developer ID + notarization | Apple Developer Program membership, Developer ID Application certificate, hardened runtime, and Apple notarization |
| **Linux** | AppImage files do not show a central OS gatekeeper popup | Mark executable (`chmod +x`) and check the `.sha256` file |

### How to Verify Your Download

Every installer on the `tauri-beta-latest` release page ships with a matching `.sha256` checksum file. Verify the checksum before opening the installer:

=== "Windows PowerShell"

    ```powershell
    Get-FileHash .\IINTS-AF-Research-Workbench-windows-x64-setup.exe -Algorithm SHA256
    ```

=== "macOS"

    ```bash
    shasum -a 256 IINTS-AF-Research-Workbench-macos.dmg
    ```

=== "Linux"

    ```bash
    sha256sum IINTS-AF-Research-Workbench-linux-x64.AppImage
    ```

Compare the printed hash with the corresponding `.sha256` file published on the same GitHub release. If they do not match, delete the download and do not run it.

### Signed In-App Updates (Always Enforced)

In-app updates inside **Settings → Check for app update** use Tauri's dedicated **minisign keypair**, independent from Windows Authenticode or Apple Developer ID certificates:

- The public key is embedded inside the app (`plugins.updater.pubkey` in `tauri.conf.json`).
- Every update package listed in `latest.json` on `tauri-beta-latest` must carry a valid signature matching that embedded public key.
- There is **no unsigned fallback** for automatic updates — if a signature fails, the updater refuses to install.

---

## For Maintainers: CI Signing & Release Configuration

The `Rust Desktop Beta Builds` GitHub Actions workflow builds Windows (`.exe`), macOS (`.dmg`), and Linux (`.AppImage`) artifacts automatically on `tauri-beta-v*` tags.

- When platform certificates are configured in repository secrets, the workflow signs and notarizes the installers automatically.
- When platform certificates are absent, the workflow still publishes beta builds using an unsigned Windows installer and an ad-hoc macOS signature, while still signing the in-app updater payload with the Tauri updater key.

### 1. In-App Updater Secrets (Required for Auto-Updates)

| Secret | Purpose |
| --- | --- |
| `TAURI_SIGNING_PRIVATE_KEY` | Minisign private key generated via `npx tauri signer generate`. |
| `TAURI_SIGNING_PRIVATE_KEY_PASSWORD` | Passphrase protecting the minisign private key. |

The release job publishes signed updater artifacts alongside `latest.json` on `tauri-beta-latest` (the single URL queried by installed apps).

!!! warning "Rotating the updater key"
    If `TAURI_SIGNING_PRIVATE_KEY` is ever lost and replaced, already-installed copies still trust only the old public key. Existing users must download and install one new manual release to pick up the replacement public key.

### 2. Optional Windows Authenticode Secrets

| Secret | Purpose |
| --- | --- |
| `WINDOWS_SIGNING_PFX_BASE64` | Base64-encoded `.pfx` Authenticode certificate. |
| `WINDOWS_SIGNING_PFX_PASSWORD` | Password for the `.pfx` file. |

When present, the workflow signs the NSIS `.exe` installer with `signtool` using SHA-256 and an RFC 3161 timestamp before generating `.sha256`.

### 3. Optional macOS Developer ID & Notarization Secrets

| Secret | Purpose |
| --- | --- |
| `MACOS_CERTIFICATE_P12_BASE64` | Base64-encoded Developer ID Application `.p12` certificate. |
| `MACOS_CERTIFICATE_PASSWORD` | Password for the `.p12` certificate. |
| `MACOS_SIGNING_IDENTITY` | Exact identity string, e.g. `Developer ID Application: Name (TEAMID)`. |
| `MACOS_KEYCHAIN_PASSWORD` | Temporary CI keychain lock password. |
| `APPLE_ID` | Apple Developer account email for `notarytool`. |
| `APPLE_TEAM_ID` | 10-character Apple Developer Team ID. |
| `APPLE_APP_SPECIFIC_PASSWORD` | App-specific password for notarization. |

When present, CI imports the certificate into a temporary keychain, signs the `.app` with hardened runtime, builds the `.dmg`, submits it via `xcrun notarytool`, staples the ticket, and writes a fresh `.sha256` checksum.

### Security Hygiene

- Never commit `.pfx`, `.p12`, private keys, or passwords to Git.
- Never distribute ad-hoc local developer builds as official releases.
- Keep `tauri-beta-latest` and versioned `tauri-beta-v*` release checksums aligned.

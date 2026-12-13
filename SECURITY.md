# Security Policy

## Supported Versions

| Branch / Release | Supported |
| :--- | :---: |
| `main` (v1.0.x) | Yes |

## Reporting a Vulnerability

If you discover a security vulnerability in `iie-h3-c`, `iie-gb10`, `server/hyperbridge_h3_server.py`, or any tool in this repository, please report it responsibly:

- **Email:** [launch@iternal.ai](mailto:launch@iternal.ai?subject=%5BSECURITY%5D%20Iternal%20Inference%20Engine%20MiniMax%20H3%20Vulnerability%20Report) with subject line `[SECURITY] Iternal Inference Engine: MiniMax H3 Vulnerability Report`
- **GitHub:** Use GitHub Security Advisories ("Report a vulnerability") on this repository if enabled
- **Do not** open a public GitHub issue for unpatched security vulnerabilities

### What to Include

- Affected component (`iie-h3-c/`, `iie-gb10/`, `server/`, `experiments/`, or `opt_h3_gb10/`)
- Description of the vulnerability and potential impact (e.g., memory corruption in C/CUDA parsers, path traversal in HTTP server endpoints, unsafe deserialization)
- Minimal reproduction steps or proof-of-concept
- Environment details (GPU architecture, CUDA version, OS)
- Suggested fix or mitigation (if known)

### Our Commitment

- We will acknowledge receipt within **2 business days**
- We will provide an initial technical assessment within **5 business days**
- We will coordinate responsible disclosure timing with you once a patch is verified

## Operational Security & Hygiene Best Practices

- **Never expose `:8080` (`iie-gb10-server`) or `:8092` (`hyperbridge_h3_server.py`) directly to the public internet** without an authenticated reverse proxy, TLS termination, and strict filesystem sandboxing for media/image paths.
- **Never commit secrets, API keys, Hugging Face tokens, private LAN IPs, SSH hostnames, or third-party model weights** to this repository.
- Verify cryptographic integrity (SHA-256 / CRC32) of locally packed `.iie` artifacts before loading them into `libiie_h3_c.so` or `libiie_gb10.so`.

## Commercial & Enterprise Security Support

For commercial licensees requiring hardened deployments, air-gapped studio builds, security audits, or SLA-backed patch response, contact [launch@iternal.ai](mailto:launch@iternal.ai?subject=Iternal%20Inference%20Engine%20MiniMax%20H3%20Enterprise%20Security).

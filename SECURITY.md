# Security Policy

## Supported Versions

| Version / Branch | Supported |
|---|---|
| `main` / `r9700-v3.0.0` (Latest Release) | Yes |
| `< r9700-v3.0.0` | No |

## Reporting a Vulnerability

Please report security vulnerabilities privately through GitHub's **Private Vulnerability Reporting** page:

- https://github.com/drwolfen/qwen3.8-flash-next-r9700-radiance/security/advisories/new

**Do not** open public GitHub issues for undisclosed vulnerabilities.

## Scope

- **In scope:** Radiance Rust crates (`crates/`), C++ core/HTTP server (`core/`), HIP kernels (`libr4d/`, `libgeneric/`, `libhalo/`), container build (`Dockerfile`), and deployment manifests (`deploy/qwen38-radiance/`).
- **Out of scope:** Upstream model weights, prompt outputs from uncensored checkpoints, and base AMD ROCm/amdgpu kernel drivers (report those upstream).

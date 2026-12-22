# Secure Digital Wallet

[![Checks](https://github.com/4li466as/secure-digital-wallet/actions/workflows/checks.yml/badge.svg)](https://github.com/4li466as/secure-digital-wallet/actions/workflows/checks.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2963b6)](LICENSE)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab)

A single-user image vault for studying how parallel search finds exact copies and visually similar images. Register a photo, scan a generated collection, then inspect the matches and export a report with checksums.

**The local demo needs no API key, GPU, or model downloads.** It runs on CPU and uses MPI when available. The four source categories are simulated. The app does not crawl the web or submit complaints.

![Secure Digital Wallet dashboard showing an empty vault, upload form, and local search capabilities](docs/preview.png)

[Quick start](#quick-start) · [First scan](#first-scan) · [Performance measurements](docs/performance.md) · [Development](#development)

## Quick start

Use 64-bit Python 3.12 and Git. The interface is already built. Run the following commands in Windows PowerShell.

```powershell
git clone https://github.com/4li466as/secure-digital-wallet.git
Set-Location secure-digital-wallet
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
.\.venv\Scripts\python.exe scripts/serve_local.py
```

<details>
<summary>Linux and macOS commands</summary>

```bash
git clone https://github.com/4li466as/secure-digital-wallet.git
cd secure-digital-wallet
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-core.txt
.venv/bin/python scripts/serve_local.py
```

</details>

Open [127.0.0.1:5000](http://127.0.0.1:5000/) and set a vault password. Stop the server with **Ctrl+C**. Set `WALLET_PORT` before startup to change the port.

## First scan

1. In **Vault**, choose [the synthetic test image](tests/fixtures/c2pa/no_manifest.jpg) from your clone and select **Register to vault**. The app accepts JPEG, PNG and WebP uploads up to 16 MiB.
2. Open **New scan**, leave **General Scan** selected and choose **Run scan**. The app generates local examples for surface web, social media, deep web and simulated Tor sources. Use **Custom Scan** to limit the search.
3. Compare **exact matches** found by SHA-256 with **near matches** that meet the 60% perceptual hash threshold. Inspect the transport label and the number of candidates each worker processed.
4. Select **Build evidence package** to export a ZIP with a manifest, file checksums and audit records. Use **Audit trail** to verify the record chain. The NCCIA handoff only records a local simulation.

A near match is a lead for manual review. The threshold can flag unrelated images and miss edited copies. Model scores cannot establish who made an image or whether it is authentic.

## How the search works

The vault stores the original image encrypted with Fernet. Each registration also receives a SHA-256 digest and a 64-bit perceptual hash. The [search driver](wallet/search.py) chooses a transport based on the installed runtime.

| Result label | Execution |
| --- | --- |
| `serial-single-process` | One worker without MPI |
| `simulated-ranks` | A local Python process pool with multiple workers |
| `mpi-mpi4py` | MPI processes launched through `mpiexec` or `mpirun` |

With MPI, rank zero broadcasts the search job, distributes candidate indices with `Scatterv` and collects results with `Gatherv`. The [matching code](wallet/scan_core.py) is shared across transports. See the [benchmark notes](docs/performance.md) for measured timings, launch overhead and the separate Tesla T4 experiment.

## Storage and privacy

- Run the server on loopback and use images you have permission to process. The default storage directory is `data/`. Set `WALLET_DATA_DIR` before first launch to choose a dedicated private directory outside the checkout.
- The encryption key lives alongside the vault. Protect the whole directory and its backups. The database, working images and exported ZIPs can contain readable data, including original metadata. On Windows, the optional [storage permissions script](scripts/protect_wallet_storage.ps1) changes access rules for a dedicated wallet directory.
- Leave external search unchecked for local use. Opting in can send image bytes, text or a public URL to a provider. The [provider guide](docs/REVERSE_IMAGE_SEARCH_SETUP.md) lists the settings and consent controls. Keep credentials outside the repository.
- This is an educational project for CS426 Parallel and Distributed Computing at Air University. The audit chain has no independent timestamping or external trust anchor.

## Optional capabilities

| Capability | Setup |
| --- | --- |
| MPI search | Install an MPI runtime such as [Microsoft MPI](https://learn.microsoft.com/en-us/message-passing-interface/microsoft-mpi), make its launcher available on `PATH`, then install `mpi4py` in the virtual environment. Restart the server and check the result label. |
| Image analysis | [requirements.txt](requirements.txt) includes the additional packages for C2PA, OCR, FAISS, face analysis and manipulation detection. Some adapters need separately licensed models. See [model paths](integrations/common.py) and the status shown in **Image analysis**. |
| Browser tests and research tools | [requirements-demo.txt](requirements-demo.txt) adds Playwright, Waitress and download utilities. Browser tests use Chrome. The [Colab notebooks](colab/) document the original experiments and expect separately prepared inputs. |

## Development

Run the checks from the repository root with the virtual environment active. The smoke test uses a disposable wallet and generated images. Provider tests use mock responses.

```bash
python -m unittest tests.test_ai_ensemble tests.test_flux_detection tests.test_public_url_search
python scripts/smoke_test.py
```

The OpenFake checkpoint comparison skips when its optional validation inputs are absent. The full research suite also needs local model weights and reference images. For the face integration tests, place the InsightFace package's `t1.jpg` sample at `tests/fixtures/face_t1.jpg` if its terms permit your use.

To edit the React background, icons or font bundle, use Node.js 22 or newer.

```bash
npm ci
npm run build
```

The build checks TypeScript and generates the local assets served by Flask. Edit the page templates in [templates/](templates/) and the main stylesheet in [static/style.css](static/style.css).

| Directory | Contents |
| --- | --- |
| [wallet/](wallet/) | Authentication, encrypted storage, audit records, search and report export |
| [analysis/](analysis/) | Analysis orchestration, model scoring and result storage |
| [integrations/](integrations/) | Optional analysis and reverse-search adapters |
| [components/](components/) | React components for the background |
| [scripts/](scripts/) | Local server, benchmarks, evaluation tools and smoke tests |
| [tests/](tests/) | Regression tests and synthetic fixtures |

## License

Original project code is available under the [MIT License](LICENSE). Third-party materials retain their own terms. See the notices for [CAT-Net and HRNet](integrations/catnet/ATTRIBUTION.md), [React and Scheduler](licenses/React.txt), [Lucide and Feather](licenses/Lucide.txt), [Tailwind CSS](licenses/TailwindCSS.txt) and [Manrope](static/manrope-license.txt). Model weights, live wallet data, private keys and course submission archives are excluded.

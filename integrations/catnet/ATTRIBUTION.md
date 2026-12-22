# CAT-Net attribution and license notices

This folder contains the project's CPU adapter (`localizer.py`) and one
vendored network definition (`_vendor/network_CAT.py`).

## 1. CAT-Net code — Apache License 2.0

The CAT-Net project and the vendored network definition come from:

- Repository: `mjkwon2021/CAT-Net` (https://github.com/mjkwon2021/CAT-Net)
- Authors: Myung-Joon Kwon, Seung-Hun Nam, In-Jae Yu, Heung-Kyu Lee,
  Changick Kim (paper: "JPEG-resistant Manipulation Localization" /
  CAT-Net, 2021).
- License of the CAT-Net repository code: **Apache License 2.0**.

The full Apache License 2.0 text is in `LICENSE-APACHE-2.0.txt`.

`_vendor/network_CAT.py` is an unchanged copy of the file from the CAT-Net
repository. It is derived from HRNet (Microsoft) and carries the original
MIT copyright header; the CAT-Net modifications are distributed under
Apache-2.0. The MIT notice for the HRNet-derived parts is in
`_vendor/LICENSE-MIT.txt`.

## 2. CAT-Net v2 checkpoint — CC-BY-4.0 (not bundled)

- File: `CAT_full_v2.pth.tar`
- Source: official CAT-Net release (`mjkwon2021/CAT-Net`), mirrored on
  Hugging Face at `jtz18/CAT-NET`.
- License: **Creative Commons Attribution 4.0 International (CC-BY-4.0)**.
- Attribution: CAT-Net v2 checkpoint by Myung-Joon Kwon et al.,
  `mjkwon2021/CAT-Net`.

The checkpoint is **not** included in this project or in the submission zip.
The application reports the CAT-Net component as `unavailable` when the file
is missing.

## 3. Inference wrapper

`localizer.py` is original code written for this project. It reproduces the
CAT-Net preprocessing and output handling around the unchanged network and
checkpoint. It is not copied from the CAT-Net repository.

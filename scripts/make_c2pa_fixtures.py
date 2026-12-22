"""Create legitimate C2PA test fixtures for the provenance component.

Fixtures are generated locally with the official ``c2pa-python`` Builder.
They are test objects only: they do not claim that any real photo or artwork
was produced or signed by a real publisher.

Fixtures produced in ``tests/fixtures/c2pa``:

* ``no_manifest.jpg``               - plain image, no C2PA manifest.
* ``valid_signed.jpg``              - real C2PA signature using the public
                                      c2pa-python test certificate chain
                                      (tests/fixtures/es256_certs.pem from the
                                      c2pa-python repository, marked
                                      FOR TESTING_ONLY). Signature and data
                                      hash are valid; the test credential is
                                      not on the C2PA trust list.
* ``untrusted_signer.jpg``          - signed with a locally generated root and
                                      leaf certificate (never trusted).
* ``expired_certificate.jpg``       - signed with a locally generated chain
                                      whose leaf expires a few seconds after
                                      signing; read after it expires.
* ``tampered_after_signing.jpg``    - valid_signed.jpg with image bytes
                                      changed after signing (manifest intact).

The public test certificate chain/key come from
https://github.com/contentauth/c2pa-python/tree/main/tests/fixtures
(Apache-2.0 / MIT). Run once to create the fixtures; the fixture files are
then committed as static test data.

Usage: python scripts/make_c2pa_fixtures.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import time
from pathlib import Path

import c2pa
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests" / "fixtures" / "c2pa"
UPSTREAM_CERTS = OUT / "c2pa_python_test_certs.pem"
UPSTREAM_KEY = OUT / "c2pa_python_test_private.key"


def _make_chain(cn: str, not_before: dt.datetime, not_after: dt.datetime):
    """Create a root CA and a leaf signing certificate (EC P-256)."""
    existing = UPSTREAM_CERTS.exists() and UPSTREAM_KEY.exists()

    root_key = ec.generate_private_key(ec.SECP256R1())
    root_name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, f"{cn} Root CA"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "SDW Audit Test Only"),
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
    ])
    root_cert = (
        x509.CertificateBuilder()
        .subject_name(root_name).issuer_name(root_name)
        .public_key(root_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before - dt.timedelta(days=1))
        .not_valid_after(not_after + dt.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=False, key_encipherment=False,
            data_encipherment=False, key_agreement=False, key_cert_sign=True,
            crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(root_key.public_key()),
                       critical=False)
        .sign(root_key, hashes.SHA256())
    )

    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf_name = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, f"{cn} Signer"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "SDW Audit Test Only"),
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
    ])
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name).issuer_name(root_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]),
                       critical=True)
        .add_extension(x509.KeyUsage(
            digital_signature=True, content_commitment=True, key_encipherment=False,
            data_encipherment=False, key_agreement=False, key_cert_sign=False,
            crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()),
                       critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(root_key.public_key()),
                       critical=False)
        .sign(root_key, hashes.SHA256())
    )
    certs_pem = (
        leaf_cert.public_bytes(serialization.Encoding.PEM)
        + root_cert.public_bytes(serialization.Encoding.PEM)
    )
    key_pem = leaf_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption())
    return certs_pem, key_pem, existing


def _manifest(title: str) -> dict:
    return {
        "claim_generator": "SDW-Audit-Fixture/1.0",
        "claim_generator_info": [{"name": "SDW Audit Fixture", "version": "1.0"}],
        "title": title,
        "format": "image/jpeg",
        "assertions": [{
            "label": "c2pa.actions",
            "data": {"actions": [{
                "action": "c2pa.created",
                "digitalSourceType":
                    "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture",
            }]},
        }],
    }


def _sign(base_jpeg: bytes, certs: bytes, key: bytes, title: str) -> bytes:
    info = c2pa.C2paSignerInfo(alg=c2pa.C2paSigningAlg.ES256,
                               sign_cert=certs, private_key=key, ta_url=None)
    out = io.BytesIO()
    with c2pa.Signer.from_info(info) as signer:
        with c2pa.Builder(_manifest(title)) as builder:
            builder.sign(signer, "image/jpeg", io.BytesIO(base_jpeg), out)
    return out.getvalue()


def _base_jpeg() -> bytes:
    img = Image.new("RGB", (96, 96))
    px = img.load()
    for y in range(96):
        for x in range(96):
            px[x, y] = ((x * 2) % 256, (y * 2) % 256, ((x + y) * 3) % 256)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Provision the upstream test chain and key locally when regenerating fixtures.

    base = _base_jpeg()
    (OUT / "no_manifest.jpg").write_bytes(base)
    now = dt.datetime.now(dt.timezone.utc)
    report: dict[str, object] = {}

    # 1. Valid signature + valid data hash, using the public test certificate.
    if UPSTREAM_CERTS.exists() and UPSTREAM_KEY.exists():
        valid = _sign(base, UPSTREAM_CERTS.read_bytes(), UPSTREAM_KEY.read_bytes(),
                      "SDW audit fixture - valid signature (test certificate)")
        (OUT / "valid_signed.jpg").write_bytes(valid)
        report["valid_signed"] = {
            "certificate": "c2pa-python public test certificate (FOR TESTING_ONLY)",
            "test_only": True,
        }
    else:
        report["valid_signed"] = {"error": "public test certificate files not found"}

    # 2. Untrusted signer: local self-generated chain, valid dates.
    certs, key, _ = _make_chain("SDW Local Untrusted Test", now - dt.timedelta(minutes=5),
                                now + dt.timedelta(days=365))
    (OUT / "untrusted_signer.jpg").write_bytes(
        _sign(base, certs, key, "SDW audit fixture - untrusted local signer"))

    # 3. Expired certificate: sign while still valid, then wait until expiry.
    certs_exp, key_exp, _ = _make_chain("SDW Local Expiring Test", now - dt.timedelta(minutes=5),
                                        now + dt.timedelta(seconds=8))
    expired = _sign(base, certs_exp, key_exp,
                    "SDW audit fixture - certificate expires after signing")
    wait = 10.0
    print(f"waiting {wait:.0f}s for the signing certificate to expire ...")
    time.sleep(wait)
    (OUT / "expired_certificate.jpg").write_bytes(expired)

    # 4. Tampered image: flip one byte of the signed JPEG scan data.
    if (OUT / "valid_signed.jpg").exists():
        signed = bytearray((OUT / "valid_signed.jpg").read_bytes())
        # Find the JUMBF/C2PA marker and alter a byte well before it.
        marker = signed.find(b"jumb")
        limit = marker if marker > 2000 else len(signed) // 2
        idx = max(600, min(limit - 100, limit // 2))
        signed[idx] ^= 0x5A
        (OUT / "tampered_after_signing.jpg").write_bytes(bytes(signed))
        report["tampered_after_signing"] = {"changed_byte_offset": idx}
    else:
        report["tampered_after_signing"] = {"error": "valid_signed.jpg missing"}

    manifest = {
        "generated_at": now.isoformat(),
        "note": ("Locally generated C2PA test fixtures. Test objects only. "
                 "Do not treat them as evidence about any real file."),
        "upstream_test_certificate_source":
            "https://github.com/contentauth/c2pa-python/tree/main/tests/fixtures",
        "files": {},
        "details": report,
    }
    for p in sorted(OUT.glob("*.jpg")):
        manifest["files"][p.name] = {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    (OUT / "fixtures_manifest.json").write_text(json.dumps(manifest, indent=2),
                                                encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

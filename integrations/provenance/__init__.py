"""Image provenance adapter (Origin Lens-inspired C2PA / Content Credentials).

Uses the official ``c2pa-python`` package (Apache-2.0/MIT, bindings to
c2pa-rs) for cryptographic manifest reading and validation, plus Pillow
for EXIF/XMP/IPTC/ICC metadata and embedded-thumbnail extraction.  No
code from Origin Lens (GPL-3.0) is copied; only its documented
capability set is reproduced using compatible libraries.
"""

from .analyzer import *  # noqa: F401,F403
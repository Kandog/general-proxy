"""Which certificates HTTPS connections trust (GovAI, and the local AI if it uses https).

Corporate networks often inspect HTTPS: a firewall re-signs every site's
certificate with the organization's own root CA. Windows trusts that root (it
is pushed by group policy), but Python's default list (certifi) does not, and
every GovAI call then fails with "CERTIFICATE_VERIFY_FAILED: self-signed
certificate in certificate chain". Using the operating system's store fixes
that without turning verification off.

SSL_TRUST (default "system"):
  system   the Windows / macOS / Linux certificate store (needs `truststore`)
  certifi  Python's bundled public CA list (the old behaviour)
SSL_CA_BUNDLE: path to a PEM file of extra CA certificates (e.g. the
  organization's root exported from certmgr.msc). Trusted in addition to the
  SSL_TRUST source.
"""

from __future__ import annotations

import logging
import ssl

log = logging.getLogger("govai_proxy")


def ssl_context(trust: str = "system", ca_bundle: str = "") -> ssl.SSLContext:
    trust = (trust or "system").strip().lower()
    if trust not in ("system", "certifi"):
        raise ValueError(f"SSL_TRUST must be 'system' or 'certifi', not {trust!r}")
    ctx: ssl.SSLContext | None = None
    if trust == "system":
        try:
            import truststore

            ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            log.warning("SSL_TRUST=system needs the 'truststore' package (pip install truststore); "
                        "falling back to Python's bundled CA list")
    if ctx is None:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    if ca_bundle:
        # Raises if the file is missing or not PEM: a wrong path must not
        # quietly leave GovAI unreachable with a misleading certificate error.
        ctx.load_verify_locations(cafile=ca_bundle)
    return ctx

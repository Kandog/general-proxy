"""Upstream path handling: what /v1/<what the client typed> becomes.

Two jobs, both here so app.py forwards one predictable string. Both exist
because request.path has already been percent-DECODED by the WSGI server
(verified on this stack: waitress + Flask 3.1 / Werkzeug 3.1 turn "/v1/a%20b"
into request.path == "/v1/a b"), and app.py then puts that decoded text
straight into a URL.

1. "." and "..". A client can write %2e%2e and get a literal ".." here, and
   requests resolves it on the way out: "/v1/../internal" reaches a path OUTSIDE
   /v1 on the upstream, which is not what "proxy /v1" promises. Werkzeug does not
   normalize the path for us (by default it only collapses repeated slashes), so
   this module does: posixpath.normpath on an ABSOLUTE path, which clamps ".."
   at /v1's root - "/v1/../internal" becomes "/v1/internal". Clamping rather
   than rejecting is what a reverse proxy in front of a directory does, and it
   answers a client that sent "%2e%2e" with the path it meant instead of a 400.

2. Re-encoding. Decode-then-interpolate is lossy the other way too: a "#" in the
   decoded text starts a fragment, so "/v1/models#legacy" silently requests
   "/v1/models" and the "#legacy" is dropped. quote() re-encodes the decoded
   path, and because it is the exact inverse of the decode above, a client that
   sent %3C gets %3C forwarded; meanwhile punctuation that would change the
   meaning of the URL we build - "#", "?", "%", space, CR/LF - is escaped.

   Nothing is REJECTED, on purpose. Whitespace and control characters are
   encodable and some of them are legal in a path this proxy has to forward: an
   LM Studio model id may contain a space, so "/v1/models/qwen3%208b" arrives
   here as "/v1/models/qwen3 8b" and must go out as %20 again - returning a 400
   would make such a model unreachable through the proxy. Checked against
   requests 2.33: a raw space, a tab and a CRLF in a prepared URL all come out
   percent-encoded, so encoding here matches what would happen anyway and removes
   the CR/LF-injection question rather than passing it downstream.

"/" stays a separator, so a client's encoded %2F cannot be told from a literal
"/" - WSGI has already merged the two and it is not recoverable at this layer.
"""

import posixpath
from urllib.parse import quote

__all__ = ["target_path"]


def target_path(raw_path: str) -> str:
    """Turn a decoded request path into the appended part of the upstream URL.

    raw_path is the part after /v1, as the WSGI server decoded it, including its
    leading "/". Returns the path with NO leading slash, normalized and
    re-encoded and safe to append to TARGET_BASE; "" for /v1 itself.

    Never raises: every character that can reach here has an encoding.
    """
    # "" and "/" both mean "the root of /v1", which app.py already handles by
    # appending nothing; keep that behaviour exactly.
    if not raw_path or raw_path == "/":
        return ""

    # Absolute, so ".." cannot climb above the root that matters: normpath keeps
    # "/.." at "/" rather than leaving a leading ".." in the path we append.
    resolved = posixpath.normpath("/" + raw_path.lstrip("/"))
    if resolved == "/":
        return ""
    # safe="/" keeps the hierarchy; everything else quoted() does not recognise
    # as safe - including "%", "#", "?", space and control characters - comes out
    # as %XX, which is what the upstream expects to receive.
    return quote(resolved[1:], safe="/")

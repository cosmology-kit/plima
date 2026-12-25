"""Backend integrations for PLIMA."""

from plima.backends import camb, ccl, classy

BACKENDS = {
    "ccl": ccl,
    "camb": camb,
    "class": classy,
}

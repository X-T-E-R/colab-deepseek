"""Single-G4 DeepSeek V4.1 Flash 1214 configuration."""

PORT = 18366
COMMIT = "aaec0942c50a7c5877833cab6fc7a8b99df29564"
GIB = 1 << 30
# ops/hybrid.py stages 61 GiB before replacing the sealed source.
BASE_RAM = 61 * GIB
BOOST_GIB = 24.875
SHM_BYTES = BASE_RAM + int(BOOST_GIB * GIB)

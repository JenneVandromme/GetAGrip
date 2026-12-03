# Factory firmware backup (our Halberd, USB serial 91E46F9027DEFE3E)

Taken 2026-12-03 from the board's UF2 bootloader drive, before flashing MEGAGRIPPER.
The factory program is Dwengo's example gripper, advertising as `my-first-gripper`.

| File | What | Restore |
|---|---|---|
| `factory_app_only.uf2` | application only (0x26000-0xE8C00), **use this first** | never touches bootloader / SoftDevice |
| `CURRENT.UF2` | raw bootloader dump (0x1000-0xEA000, incl. SoftDevice S140 6.1.1) | exact image, fallback |
| `INFO_UF2.TXT` | bootloader version info | - |
| `SHA256SUMS` | checksums (`sha256sum -c SHA256SUMS`) | - |

**Restore:** double-tap the Halberd button → drive **HALBERD** appears → copy `factory_app_only.uf2`
onto it. The board reboots into the factory program (check: `scripts/halberd_check.py` lists
`my-first-gripper`). Bootloader and SoftDevice are never modified by flashing applications.

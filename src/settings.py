"""Causal discovery settings shared by every stage. See PLAN.md and its addenda."""
PC_ALPHA = 0.01          # as pre-registered
FDR_METHOD = "none"      # the K0 sweep showed BH correction changes nothing at this level (addendum 1)
TAU_ATLAS = 6
TAU_AUDIT = 4
N_BOOT = 16            # 100 were planned; one pass takes about 30 minutes on this laptop (addendum 2)
BOOT_BLOCK = 12
AUDIT_YEARS = (1979, 2014)

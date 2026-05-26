# Hardware constants — your device
MAX_WARPS_PER_SM    = 48    # 1536 threads / 32
MAX_BLOCKS_PER_SM   = 16
REGS_PER_SM         = 65536
SMEM_PER_SM_B       = 164 * 1024  # 167936 bytes — unified L1+shared pool

def compute_actual_occupancy(BLOCKX, BLOCKY, registers, smem_bytes):
    block_size       = BLOCKX * BLOCKY
    warps_per_block  = block_size // 32

    # Limit 1: block count ceiling
    limit_blocks     = MAX_BLOCKS_PER_SM

    # Limit 2: register file — registers are allocated in granules of 256 on sm_87
    if registers > 0:
        regs_per_block_granular = (
            ((registers * block_size) + 255) // 256
        ) * 256
        limit_by_regs = REGS_PER_SM // regs_per_block_granular
    else:
        limit_by_regs = MAX_BLOCKS_PER_SM

    # Limit 3: shared memory — note smem is carved from the 164KB unified pool
    # The kernel's static smem + 1KB reserved per block
    RESERVED_SMEM_PER_BLOCK_B = 1024
    effective_smem = smem_bytes + RESERVED_SMEM_PER_BLOCK_B
    if effective_smem > 0:
        limit_by_smem = SMEM_PER_SM_B // effective_smem
    else:
        limit_by_smem = MAX_BLOCKS_PER_SM

    actual_blocks_per_SM = min(limit_blocks, limit_by_regs, limit_by_smem,
                                MAX_WARPS_PER_SM // warps_per_block)
    actual_warps_per_SM  = actual_blocks_per_SM * warps_per_block
    actual_occupancy     = actual_warps_per_SM / MAX_WARPS_PER_SM

    return {
        'actual_occupancy':      actual_occupancy,
        'actual_warps_per_SM':   actual_warps_per_SM,
        'actual_blocks_per_SM':  actual_blocks_per_SM,
        'limiting_factor':       min(limit_blocks, limit_by_regs, limit_by_smem),
    }

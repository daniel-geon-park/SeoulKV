"""Static data movement routes for disjoint groups of KV workers."""


def dataflow_pair(tt, read_noc):
    """Keep both RISCs on opposite NoCs without overriding request VCs."""
    write_noc = tt.NOC.NOC_0 if read_noc == tt.NOC.NOC_1 else tt.NOC.NOC_1
    return (
        tt.DataMovementConfigDescriptor(
            processor=tt.DataMovementProcessor.RISCV_1, noc=read_noc
        ),
        tt.DataMovementConfigDescriptor(
            processor=tt.DataMovementProcessor.RISCV_0, noc=write_noc
        ),
    )

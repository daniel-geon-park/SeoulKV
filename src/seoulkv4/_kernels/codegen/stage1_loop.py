"""An entry point for tiled Stage I. The one-wave specialization has no join."""

ENTRY = r"""
#if SKV4_CODEGEN_WAVES >= 2
struct Stage1Job {
    uint32_t wave;
    template<class T>
    inline T read(uint32_t index) const {
        const uint32_t mapping=kernel_compile_time_args[SKV4_WAVE_MAP+index];
        return get_arg_val<T>((mapping&0xffffu)+wave*(mapping>>16));
    }
};
#if SKV4_CODEGEN_WAVE_DM
static void stage1_join(uint32_t epoch) {
    constexpr uint32_t peers=SKV4_WAVE_PEERS;
    constexpr uint32_t n=SKV4_WAVE_SIZE;
    const uint32_t me=get_arg_val<uint32_t>(SKV4_WAVE_RANK);
    using Word=volatile tt_l1_ptr uint32_t*;
    const uint32_t addr=get_semaphore(SKV4_SEM_WAVE);
    auto send=[&](uint32_t i) {
        const uint32_t xy=kernel_compile_time_args[peers+i];
        noc_semaphore_inc(get_noc_addr(xy&255,xy>>8,addr),1);
    };
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    // One semaphore fits beside all Coarse channels. The root counts
    // two arrivals per local worker and one per other group. Other
    // leaders count local arrivals plus a release from the root.
    constexpr uint32_t width=SKV4_WAVE_GROUP, groups=(n+width-1)/width;
    const uint32_t leader=me/width*width;
    const uint32_t count=n-leader<width ? n-leader : width;
    const uint32_t threshold=epoch*(leader ? 2*count+1 : 2*count+groups-1);
    send(leader);
    auto wait=[=](uint32_t target) {
        noc_semaphore_wait_min(reinterpret_cast<Word>(addr),target);
    };
#if SKV4_CODEGEN_WAVE_WRITER
    if(me==leader) {
        if(me) { wait(threshold-1); send(0); }
        wait(threshold);
        if(!me) for(uint32_t i=width;i<n;i+=width) send(i);
        for(uint32_t i=1;i<count;++i) send(me+i);
    }
#endif
    noc_async_atomic_barrier();
    wait(me==leader ? threshold : epoch);
}
#endif
static void run_stage1_wave(Stage1Job job);
void kernel_main() {
    for(uint32_t turn=0;turn<SKV4_CODEGEN_WAVES;++turn) {
        run_stage1_wave({turn});
        if(turn+1<SKV4_CODEGEN_WAVES) {
            // All publications on a given processor are complete. Preserve
            // cumulative credits but return peer-visible buffers to their base.
#if SKV4_CODEGEN_WAVE_DM
            stage1_join(turn+1);
#endif
#if !defined(TRISC_MATH)
            for(uint32_t i=0;i<32;++i) {
                auto& fifo=get_local_cb_interface(i);
                fifo.fifo_wr_ptr=fifo.fifo_rd_ptr=fifo.fifo_limit-fifo.fifo_size;
                fifo.fifo_wr_tile_ptr=0;
            }
#endif
        }
    }
}
#define get_arg_val skv4_job.read
static void run_stage1_wave([[maybe_unused]] Stage1Job skv4_job) {
#else
void kernel_main() {
#endif
"""

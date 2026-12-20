// Linux per-thread core PMU group. No sampling, privilege changes, or
// multiplexing correction; the enabled/running times are retained.
#pragma once
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

struct PmuResult {
    std::uint64_t enabled, running;
    std::array<std::uint64_t, 6> counts;
};
class Pmu {
    std::array<int,6> fd_{{-1,-1,-1,-1,-1,-1}};
    void ctl(unsigned long op) {
        if(ioctl(fd_[0],op,PERF_IOC_FLAG_GROUP)<0)
            throw std::system_error(errno,std::generic_category(),"PMU ioctl");
    }
public:
    Pmu() {
        constexpr std::array<std::uint32_t,6> types{
            PERF_TYPE_HARDWARE, PERF_TYPE_HARDWARE, PERF_TYPE_HARDWARE,
            PERF_TYPE_HARDWARE, PERF_TYPE_HARDWARE, PERF_TYPE_HW_CACHE};
        constexpr std::array<std::uint64_t,6> configs{
            PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS,
            PERF_COUNT_HW_BRANCH_INSTRUCTIONS,PERF_COUNT_HW_BRANCH_MISSES,
            PERF_COUNT_HW_CACHE_MISSES,
            PERF_COUNT_HW_CACHE_L1D | (PERF_COUNT_HW_CACHE_OP_READ<<8) | (PERF_COUNT_HW_CACHE_RESULT_MISS<<16)};
        try {
            for(size_t i=0;i<fd_.size();++i) {
                perf_event_attr a{}; a.size=sizeof(a); a.type=types[i]; a.config=configs[i];
                a.disabled=i==0; a.exclude_kernel=1; a.exclude_hv=1;
                a.read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
                fd_[i]=syscall(SYS_perf_event_open,&a,0,-1,i?fd_[0]:-1,0);
                if(fd_[i]<0) throw std::system_error(errno,std::generic_category(),"PMU event "+std::to_string(i));
            }
        } catch (...) { for(auto f:fd_) if(f>=0) close(f); throw; }
    }
    ~Pmu(){for(auto f:fd_) if(f>=0) close(f);}
    Pmu(const Pmu&)=delete; Pmu& operator=(const Pmu&)=delete;
    void start(){ctl(PERF_EVENT_IOC_RESET);ctl(PERF_EVENT_IOC_ENABLE);}
    PmuResult stop(){
        ctl(PERF_EVENT_IOC_DISABLE);
        std::array<std::uint64_t,9> b{};
        if(read(fd_[0],b.data(),sizeof(b))!=sizeof(b) || b[0]!=6 || b[2]==0)
            throw std::runtime_error("PMU group unavailable or truncated");
        return {b[1],b[2],{b[3],b[4],b[5],b[6],b[7],b[8]}};
    }
};

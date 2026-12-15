#pragma once

#include <cstdint>
#include <bit>

#ifdef DEBUG
    #define SDL_CHECK(call)\
        do{\
            if((call) == nullptr)\
            {\
                SDL_LogError(SDL_LOG_CATEGORY_ERROR, "SDL call error at %s:%d\n Call: %s\n Error: %s\n",\
                    __FILE__, __LINE__, #call,\
                    SDL_GetError());\
                std::abort();
            }\
        }while(0)

#else
    #define SDL_CHECK(call) (call)
#endif


namespace H_GS
{
    inline int get_msb_index(uint32_t n)
    {
        if(n == 0) return -1;
        // for older c++ <20 __builtin_clz can be used instead of std::countl_zero
        return 31 - std::countl_zero(n);
    }
}

#include <iostream>
#include <memory>

#include "defines.hpp"

#include "include/defines.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include "include/ppm.hpp"
#include "include/renderer.hpp"
#include "renderer_cuda.cuh"
#include "vendored/SDL/include/SDL3/SDL_render.h"

namespace
{
    SDL_Window *window = nullptr;
    SDL_Renderer *renderer = nullptr;
    SDL_Texture *texture = nullptr;
    bool done = false;
}

bool initSDL()
{
    if(!SDL_Init(SDL_INIT_VIDEO))
    {
        SDL_LogError(SDL_LOG_CATEGORY_ERROR, "Could not SDL_Init: %s\n", SDL_GetError());
        return false;
    }

    window = SDL_CreateWindow(
        "siabadaba",
        CONSTANT::WIDTH,
        CONSTANT::HEIGHT,
        0
    );

    if(window == nullptr)
    {
        SDL_LogError(SDL_LOG_CATEGORY_ERROR, "Could not create window: %s\n", SDL_GetError());
        return false;
    }

    renderer = SDL_CreateRenderer(window, NULL);
    if(renderer == nullptr)
    {
        SDL_LogError(SDL_LOG_CATEGORY_ERROR, "Could not create renderer: %s\n", SDL_GetError());
        return false;
    }

    texture = SDL_CreateTexture(
        renderer, SDL_PIXELFORMAT_RGB24,
        SDL_TEXTUREACCESS_STATIC,
        static_cast<int>(CONSTANT::WIDTH),
        static_cast<int>(CONSTANT::HEIGHT)
    );
    if(texture == nullptr)
    {
        SDL_LogError(SDL_LOG_CATEGORY_ERROR, "Could not create texture: %s\n", SDL_GetError());
        return false;
    }

    return true;
}

int main()
{
    std::shared_ptr<H_GS::Renderer> h_render = std::make_shared<H_GS::Renderer>();
    if(!initSDL())
    {
        std::cerr << "initSDL Error!\n";
        exit(1);
    }

    r.w = 100;
    r.h = 50;
    while(!done)
    {
        SDL_Event event;

        while(SDL_PollEvent(&event))
        {
            switch (event.type){
                case SDL_EVENT_KEY_DOWN:
                    SDL_Log("Key pressed: %d\n", event.key.scancode);
                    if(event.key.scancode == SDL_SCANCODE_ESCAPE)
                    {
                        done = true;
                    }
                    else if(event.key.scancode == SDL_SCANCODE_R)
                    {
                        SDL_Log("Rendering!\n");
                        D_GS::renderPPM(h_render);
                        SDL_UpdateTexture(texture, nullptr, h_render->getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));
                    }
                    break;
                case SDL_EVENT_QUIT:
                    SDL_Log("QUIT!\n");
                    done = true;
                    break;
                default:
                    // SDL_Log("Unhandled event!");
                    break;
            }
        }

        SDL_SetRenderDrawColor(renderer, 0xFF, 0, 0, 0xFF);
        SDL_RenderClear(renderer);
        SDL_RenderTexture(renderer, texture, nullptr, nullptr);
        SDL_RenderPresent(renderer);
    }

    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}

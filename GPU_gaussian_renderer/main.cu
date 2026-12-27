#include <iostream>
#include <memory>

#include "defines.hpp"

#include "include/camera.hpp"
#include "include/defines.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_main.h>

#include "include/ppm.hpp"
#include "include/renderer.hpp"
#include "renderer_cuda.cuh"
#include "vendored/SDL/include/SDL3/SDL_render.h"
#include "vendored/SDL/include/SDL3/SDL_scancode.h"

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
    D_GS::GaussianRenderer rend;
    if(!initSDL())
    {
        std::cerr << "initSDL Error!\n";
        exit(1);
    }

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
                        rend.Render(Movement::NONE);

                        SDL_UpdateTexture(texture, nullptr, rend.getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));
                    }
                    else if(event.key.scancode == SDL_SCANCODE_SPACE || event.key.scancode == SDL_SCANCODE_UP)
                    {
                        rend.Render(Movement::UP);

                        SDL_UpdateTexture(texture, nullptr, rend.getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));
                    }
                    else if(event.key.scancode == SDL_SCANCODE_LCTRL || event.key.scancode == SDL_SCANCODE_RCTRL || event.key.scancode == SDL_SCANCODE_DOWN)
                    {
                        rend.Render(Movement::DOWN);

                        SDL_UpdateTexture(texture, nullptr, rend.getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));
                    }
                    else if(event.key.scancode == SDL_SCANCODE_A || event.key.scancode == SDL_SCANCODE_LEFT)
                    {
                        rend.Render(Movement::LEFT);

                        SDL_UpdateTexture(texture, nullptr, rend.getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));
                    }
                    else if(event.key.scancode == SDL_SCANCODE_D || event.key.scancode == SDL_SCANCODE_RIGHT)
                    {
                        rend.Render(Movement::RIGHT);

                        SDL_UpdateTexture(texture, nullptr, rend.getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));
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

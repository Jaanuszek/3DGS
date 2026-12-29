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
#include "vendored/SDL/include/SDL3/SDL_events.h"
#include "vendored/SDL/include/SDL3/SDL_keyboard.h"
#include "vendored/SDL/include/SDL3/SDL_mouse.h"
#include "vendored/SDL/include/SDL3/SDL_render.h"
#include "vendored/SDL/include/SDL3/SDL_scancode.h"
#include "vendored/SDL/include/SDL3/SDL_timer.h"

namespace
{
    SDL_Window *window = nullptr;
    SDL_Renderer *renderer = nullptr;
    SDL_Texture *texture = nullptr;
    bool done = false;
    bool mouseVisible = false;

    // States is the state of the key that was in previous frame
    // Event has to be pooled every frame, but state can be persistant
    // and does not need pooling, thus it's faster and introduce
    // lower delay
    const bool* key_states = SDL_GetKeyboardState(nullptr);

    // Mouse offset
    float x_d{};
    float y_d{};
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
    // SDL_SetWindowRelativeMouseMode(window, true);
    // SDL_WarpMouseInWindow(window,
    //     static_cast<float>(CONSTANT::WIDTH) / 2,
    //     static_cast<float>(CONSTANT::HEIGHT) / 2);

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

Movement getUserMovement()
{
    Movement mov = Movement::NONE;
    if(key_states[SDL_SCANCODE_SPACE])
        mov = Movement::UP;
    if(key_states[SDL_SCANCODE_LCTRL] || key_states[SDL_SCANCODE_RCTRL])
        mov = Movement::DOWN;
    if(key_states[SDL_SCANCODE_A] || key_states[SDL_SCANCODE_LEFT])
        mov = Movement::LEFT;
    if(key_states[SDL_SCANCODE_D] || key_states[SDL_SCANCODE_RIGHT])
        mov = Movement::RIGHT;
    if(key_states[SDL_SCANCODE_W] || key_states[SDL_SCANCODE_UP])
        mov = Movement::FORWARD;
    if(key_states[SDL_SCANCODE_S] || key_states[SDL_SCANCODE_DOWN])
        mov = Movement::BACKWARD;
    return mov;
}



int main()
{
    D_GS::GaussianRenderer rend;
    if(!initSDL())
    {
        std::cerr << "initSDL Error!\n";
        exit(1);
    }
    double deltaTime = 0.0f;

    Uint64 lastTime = SDL_GetPerformanceCounter();
    while(!done)
    {
        Uint64 now = SDL_GetPerformanceCounter();
        deltaTime = static_cast<double>(now - lastTime)
            / static_cast<double>(SDL_GetPerformanceFrequency());
        lastTime = now;

        x_d = 0.0f;
        y_d = 0.0f;

        SDL_Event event;

        while(SDL_PollEvent(&event))
        {
            switch (event.type){
                case SDL_EVENT_WINDOW_FOCUS_GAINED:
                    SDL_SetWindowRelativeMouseMode(window, true);
                    SDL_WarpMouseInWindow(window,
                        static_cast<float>(CONSTANT::WIDTH) / 2,
                        static_cast<float>(CONSTANT::HEIGHT) / 2);
                    break;
                case SDL_EVENT_KEY_DOWN:
                    SDL_Log("Key pressed: %d\n", event.key.scancode);
                    if(event.key.scancode == SDL_SCANCODE_ESCAPE)
                    {
                        done = true;
                    }
                    else if(event.key.scancode == SDL_SCANCODE_R)
                    {
                        SDL_Log("Rendering!\n");
                        rend.Render(Movement::NONE, x_d, y_d, deltaTime);

                        SDL_UpdateTexture(texture, nullptr, rend.getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));
                    }
                    else if(event.key.scancode == SDL_SCANCODE_M)
                    {
                        mouseVisible = !mouseVisible;
                        SDL_SetWindowRelativeMouseMode(window, mouseVisible);
                    }
                    break;
                case SDL_EVENT_QUIT:
                    SDL_Log("QUIT!\n");
                    done = true;
                    break;
                case SDL_EVENT_MOUSE_MOTION:
                    x_d += event.motion.xrel;
                    y_d += event.motion.yrel;
                    break;
                default:
                    // SDL_Log("Unhandled event!");
                    break;
            }
        }

        Movement mov = getUserMovement();
        rend.Render(mov, x_d, y_d, deltaTime);
        SDL_UpdateTexture(texture, nullptr, rend.getImage().data(), CONSTANT::WIDTH * sizeof(H_GS::pixel));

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

// SPDX-License-Identifier: BSD-2-Clause-Patent
// clang++ main.cpp -framework OpenGL -Wno-deprecated-declarations -o vertex-conversion
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl.h>
#include <OpenGL/glext.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

static GLuint shader(GLenum stage, const char *source) {
    GLuint sh = glCreateShader(stage);
    glShaderSource(sh, 1, &source, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[4096]; glGetShaderInfoLog(sh, sizeof(log), nullptr, log); std::fprintf(stderr, "%s\n", log); return 0; }
    return sh;
}
int main(int argc, char **argv) {
    bool software = argc == 2 && std::strcmp(argv[1], "software") == 0;
    CGLPixelFormatAttribute hw[] = {kCGLPFAAccelerated, static_cast<CGLPixelFormatAttribute>(0)};
    CGLPixelFormatAttribute sw[] = {kCGLPFARendererID, static_cast<CGLPixelFormatAttribute>(0x20400), static_cast<CGLPixelFormatAttribute>(0)};
    CGLPixelFormatObj pf = nullptr;
    CGLContextObj ctx = nullptr;
    GLint count = 0;
    if (CGLChoosePixelFormat(software ? sw : hw, &pf, &count) || !count ||
        CGLCreateContext(pf, nullptr, &ctx) || CGLSetCurrentContext(ctx)) return 2;
    std::printf("Renderer: %s; GL: %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
    const char *vs = "#version 110\nattribute vec2 position; attribute vec2 value; varying vec2 v; uniform float scale; uniform float bias; void main(){gl_Position=vec4(position,0.,1.);v=(value+vec2(bias))*scale;}";
    const char *fs = "#version 110\nvarying vec2 v; void main(){gl_FragColor=vec4(v,0.,1.);}";
    GLuint a = shader(GL_VERTEX_SHADER, vs), b = shader(GL_FRAGMENT_SHADER, fs);
    if (!a || !b) return 2;
    GLuint p = glCreateProgram(); glAttachShader(p, a); glAttachShader(p, b);
    glBindAttribLocation(p, 0, "position"); glBindAttribLocation(p, 1, "value"); glLinkProgram(p);
    GLint linked = 0; glGetProgramiv(p, GL_LINK_STATUS, &linked); if (!linked) return 2;
    glUseProgram(p);
    GLuint tex, fb; glGenTextures(1, &tex); glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glGenFramebuffersEXT(1, &fb); glBindFramebufferEXT(GL_FRAMEBUFFER_EXT, fb);
    glFramebufferTexture2DEXT(GL_FRAMEBUFFER_EXT, GL_COLOR_ATTACHMENT0_EXT, GL_TEXTURE_2D, tex, 0);
    if (glCheckFramebufferStatusEXT(GL_FRAMEBUFFER_EXT) != GL_FRAMEBUFFER_COMPLETE_EXT) return 2;
    glViewport(0, 0, 4, 4); glDisable(GL_BLEND); glDisable(GL_DITHER);
    float pos[] = {-1,-1, 3,-1, -1,3};
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, pos); glEnableVertexAttribArray(0); glEnableVertexAttribArray(1);
    uint16_t us[] = {41,42,41,42,41,42}; int16_t si[] = {-41,42,-41,42,-41,42};
    uint32_t ui[] = {41,42,41,42,41,42}; float fl[] = {41,42,41,42,41,42};
    uint16_t norm[] = {0,65535,0,65535,0,65535};
    struct Case { const char *name; GLenum type; GLboolean normalized; const void *data; float scale, bias; int r, g; };
    const Case cases[] = {
        {"ushort",GL_UNSIGNED_SHORT,GL_FALSE,us,1.f/255,0,41,42},
        {"float",GL_FLOAT,GL_FALSE,fl,1.f/255,0,41,42},
        {"short-negative",GL_SHORT,GL_FALSE,si,1.f/255,64,23,106},
        {"uint",GL_UNSIGNED_INT,GL_FALSE,ui,1.f/255,0,41,42},
        {"ushort-normalized",GL_UNSIGNED_SHORT,GL_TRUE,norm,1,0,0,255},
        {"ushort-again",GL_UNSIGNED_SHORT,GL_FALSE,us,1.f/255,0,41,42},
    };
    int failures = 0;
    for (const auto &c : cases) {
        glUniform1f(glGetUniformLocation(p,"scale"), c.scale); glUniform1f(glGetUniformLocation(p,"bias"), c.bias);
        glVertexAttribPointer(1,2,c.type,c.normalized,0,c.data);
        glClearColor(1,0,1,1); glClear(GL_COLOR_BUFFER_BIT); glDrawArrays(GL_TRIANGLES,0,3);
        uint8_t pixels[64]; glReadPixels(0,0,4,4,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
        GLenum error = glGetError(); bool ok = error == GL_NO_ERROR;
        for (int i=0;i<16;++i) ok = ok && std::abs(int(pixels[i*4])-c.r)<=1 && std::abs(int(pixels[i*4+1])-c.g)<=1 && pixels[i*4+2]==0 && pixels[i*4+3]==255;
        std::printf("%s %s RG=%u,%u expected=%d,%d GL=0x%x\n",ok?"PASS":"FAIL",c.name,pixels[0],pixels[1],c.r,c.g,error);
        failures += !ok;
    }
    glDeleteFramebuffersEXT(1,&fb); glDeleteTextures(1,&tex); glDeleteProgram(p); glDeleteShader(a); glDeleteShader(b);
    CGLSetCurrentContext(nullptr); CGLDestroyContext(ctx); CGLDestroyPixelFormat(pf);
    return failures ? 1 : 0;
}

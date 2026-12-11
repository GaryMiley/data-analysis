#include <mach-o/dyld.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__arm64__)
static const char *arch = "arm64";
#elif defined(__x86_64__)
static const char *arch = "x86_64";
#else
#error Unsupported Mac CPU
#endif

static const char bootstrap[] =
    "import os, runpy, sys\n"
    "from pathlib import Path\n"
    "resources = Path(os.environ['FPGA_MAC_CONTENTS']) / 'Resources'\n"
    "runpy.run_path(str(resources / 'bootstrap.py'), run_name='__main__')\n";

int main(int argc, char *argv[]) {
    char reported[PATH_MAX];
    char executable[PATH_MAX];
    uint32_t size = sizeof(reported);
    if (_NSGetExecutablePath(reported, &size) || !realpath(reported, executable)) {
        fputs("Unable to locate the ARM Workbench application.\n", stderr);
        return 1;
    }
    char *leaf = strrchr(executable, '/');
    if (!leaf) return 1;
    *leaf = '\0';
    leaf = strrchr(executable, '/');
    if (!leaf) return 1;
    *leaf = '\0';
    if (setenv("FPGA_MAC_CONTENTS", executable, 1) || setenv("FPGA_MAC_ARCH", arch, 1)) {
        perror("Unable to initialize the app");
        return 1;
    }

    char python[PATH_MAX];
    int written = snprintf(python, sizeof(python), "%s/Resources/runtime/%s/bin/python3.13", executable, arch);
    if (written < 0 || (size_t)written >= sizeof(python)) return 1;
    char **args = calloc((size_t)argc + 5, sizeof(char *));
    if (!args) return 1;
    args[0] = python;
    args[1] = "-I";
    args[2] = "-B";
    args[3] = "-c";
    args[4] = (char *)bootstrap;
    size_t out = 5;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-psn_", 5) != 0) args[out++] = argv[i];
    }
    execv(python, args);
    perror("Unable to start the bundled Python runtime");
    free(args);
    return 1;
}

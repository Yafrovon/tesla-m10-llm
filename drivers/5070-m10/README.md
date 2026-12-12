# Linux driver coexistence

The tested RTX 5070 used NVIDIA open modules while the Maxwell M10 used proprietary modules. These host-specific scripts prepared a renamed open module build and launched the main process inside a private mount namespace. The helper process used the M10 driver outside that namespace. Inspect the PCI addresses, module build paths, local account defaults, CUDA and driver versions before using these scripts. The load script changes device binding. Driver changes are separate from benchmark and repository setup.

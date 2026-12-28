# XFOIL 6.99

XFOIL is the physics program that judges the designs. It is not part of this project's own work: it was written by
Mark Drela and Harold Youngren and is free software under the GNU General Public License, version 2 or later (`GPL-2.txt`).
Official page: https://web.mit.edu/drela/Public/web/xfoil/

* `xfoil.exe`: the unchanged Windows program. The code finds it here by itself.
* `Xfoil699src.zip`: its source code.

Linux or WSL: `sudo apt install xfoil`, then in the project folder `gcc -shared -fPIC -o src/nofpe.so src/nofpe.c`.
Any other place: set the environment variable `XFOIL_EXE` to the full path of the program.

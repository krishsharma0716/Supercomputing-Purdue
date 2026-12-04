# Supercomputing@Purdue Onboarding: Approximating π

Welcome! In this project you'll approximate π using nothing but a square, a
circle, and a whole lot of random points. Along the way you'll write some C++,
make it run on many cores at once, submit it to a real cluster, and look at what
your results actually mean.

## Table of Contents

* [Pre-Code Stuff](#pre-code-stuff)
* [The Idea](#the-idea)
* [1. Monte Carlo Simulation](#1-monte-carlo-simulation)
* [2. Making it Measurable](#2-making-it-measurable)
* [3. OpenMP Parallelization](#3-openmp-parallelization)
* [4. Handling Race Conditions](#4-handling-race-conditions)
* [5. SLURM Job Submission](#5-slurm-job-submission)
* [6. Data Analysis](#6-data-analysis)

---

## Pre-Code Stuff

* Download and set up [VS Code](https://code.visualstudio.com/) if you don't already have it.
* Make sure you have a C++ compiler (`clang++` on Mac, `g++` on Linux/WSL). Run
  `clang++ --version` or `g++ --version` in a terminal to check.
* For Section 3, you'll need a compiler that supports OpenMP. On Linux/WSL, `g++`
  already does. On Mac, Apple's built-in `clang++` does **not**, so install
  Homebrew's version with `brew install llvm libomp`.
* For Section 6, you'll need Python 3 with matplotlib (`pip install matplotlib`).
* Make a new folder and call it `Firstname_Lastname_pi`.
* Inside it, make your main C++ file: `main.cpp`.

---

## The Idea

You can approximate π with just a square, a circle, and some points. That's what
we're going to do here with some C++ code!

Before we begin any coding problem, it's always good to get the lay of the land:
define our bounds, what we're looking for, and what we actually have.

Our bounds in this case are a **square with a side length of 2** and a **circle
of radius 1** inscribed inside it, both centered at $(0, 0)$.

* The area of the square is $2 \times 2 = 4$.
* The area of the circle is $\pi r^2 = \pi (1)^2 = \pi$.
* So the ratio of their areas is $\frac{\pi}{4}$.

To start, we scatter random points (or "darts") uniformly across the square. The
more points we have, the more accurate our approximation will be. We then count
the fraction of points that land inside the circle:

$$\frac{\text{points inside circle}}{\text{total points}}$$

Lastly, we multiply that fraction by 4 to get an approximation of π.

Why does this work? Because the points are spread out uniformly, the chance that
one lands in a region equals that region's share of the total area:

$$P(\text{inside}) = \frac{\text{area of circle}}{\text{area of square}} = \frac{\pi}{4}
\quad\Longrightarrow\quad
\pi \approx 4 \times \frac{\text{points inside circle}}{\text{total points}}$$

---

## 1. Monte Carlo Simulation

The process of using randomness to approximate something is called a **Monte
Carlo simulation**. It's typically used when the thing you're trying to calculate
is too hard (or impossible) to calculate exactly, usually because there are too
many variables or too much randomness involved. Our π problem is a nice, simple
example to learn it on.

First we have to set up our environment, which means translating everything above
into code we can run.

We'll have two functions in our main file:

* `montecarlo()`: our random point generation function
* `main()`: runs the code

Let's start with `montecarlo()`.

### Setting up `montecarlo()`

One thing we'll tell our Monte Carlo function is **how many points to generate**.
Add that as the function's input:

```cpp
long long montecarlo(long long numPoints)
```

We use `long long` so we don't run into **integer overflow**. A regular `int`
tops out around 2.1 billion, and we're going to generate millions (eventually
billions) of points. The function returns the number of points that landed in
the circle, so that's a `long long` too. `numPoints` is the number of points we
want our program to randomly place to find π. More points means a closer
approximation of π.

We need these variables:

```cpp
int radius = 1;          // defining our circle
double x = 0;            // x position of a point
double y = 0;            // y position of a point
double sumOfSq = 0;      // x^2 + y^2 (explained below)
long long inCircle = 0;  // total number of points in the circle
```

### Setting boundaries

The goal here is to define boundaries for our shapes so we can do two things:
make sure the points we randomly generate are **inside our square**, and check
whether each of those points is **inside our circle**.

How do we do that in code? Let's think about it. When we draw a square on grid
paper, we find the corner points we want and connect them with lines. Similarly,
in code we define our shapes using their boundaries. For our square, the corners
are $(-1, -1)$, $(-1, 1)$, $(1, 1)$, and $(1, -1)$. You could even write them down
as a 2D array with 4 rows and 2 columns (4 corners, 2 axes).

Looking at those corners tells us what we really need: **x goes from -1 to 1, and
y goes from -1 to 1.** That min and max is exactly what we'll hand to our random
number generator, which completes our first goal: every point gets generated
inside the square. (So the corner array is a nice way to *picture* the square,
but the generator never actually reads it. The bounds end up living in the
generator's range of `-1.0` to `1.0`, which you'll see below.)

One goal left: checking whether our points are in our circle of radius 1.

This one's trickier, since a circle doesn't have straight-edge boundaries we can
just throw an "if less than" statement at. Our only boundary is the **radius**,
and that comes in handy here. Since our circle is inscribed in our square and both
are centered at $(0, 0)$, we can simply check the **distance from the center of
the circle to our point** and see if it's less than our radius!

The distance formula, for a point $(x, y)$ and a circle centered at $(h, k)$:

$$D = \sqrt{(x-h)^2 + (y-k)^2}$$

Our center is $(0, 0)$, so $h = 0$ and $k = 0$ and those drop out:

$$D = \sqrt{x^2 + y^2}$$

Since the edge of the circle is always 1 unit away from the center, if $D$ is
greater than 1, the point is outside the circle. If it's less than or equal to 1,
it's inside.

But square roots are computationally expensive, and we're about to do this
millions of times. So let's square both sides and get rid of it:

$$D^2 = x^2 + y^2$$

A point is inside the circle when its distance is at most the radius $R$, so plug
in $R$ and switch to an inequality:

$$x^2 + y^2 \le R^2$$

That's our circle test! We store $x^2 + y^2$ in our `sumOfSq` variable.

> **Note:** since our radius is 1, and $1^2 = 1$, checking `sumOfSq <= radius`
> gives the same answer as `sumOfSq <= radius * radius`. If you ever change the
> radius, though, make sure you compare against the radius **squared**.

Nice, you just turned something in the physical world into the digital world.
This is a core component of our club: we build projects tackling real-world
problems that may not translate cleanly into code, and we have to leverage the
math and science tools we have to make it possible. Don't be afraid if you don't
know how to conjure this on the spot. That's the point of this club: to teach and
guide you on how to tackle these problems.

### Generating random variables

C++ gives us everything we need in the `<random>` library. Add these lines inside
`montecarlo()`, before the loop:

```cpp
std::random_device random;                                // grabs a truly random starting value from your computer
std::mt19937 gen(random());                               // our random number generator, seeded with that value
std::uniform_real_distribution<double> distro(-1.0, 1.0); // shapes the output into decimals between -1 and 1
```

Here's what each piece does:

* **`std::random_device`** asks your computer for a random number to use as a
  starting point (called a **seed**).
* **`std::mt19937`** is the generator itself (the "Mersenne Twister"). It's fast
  and produces high-quality random numbers, which matters when we need millions
  of them.
* **`std::uniform_real_distribution<double> distro(-1.0, 1.0)`** turns the
  generator's raw output into decimal numbers spread **evenly** between -1 and 1.
  This is where our square's boundaries from earlier end up!

Every time we call `distro(gen)`, we get a brand new random number in our square's
range.

### Throwing the darts

Now we put it all together. For each point: generate an x, generate a y, compute
`sumOfSq`, and check whether it's inside the circle.

```cpp
for (long long i = 0; i < numPoints; i++) {
    x = distro(gen);
    y = distro(gen);
    sumOfSq = x*x + y*y;

    if (sumOfSq <= radius) {
        inCircle++;
    }
}

return inCircle;
```

Notice the loop counter `i` is a `long long` too. If `numPoints` is bigger than
what an `int` can hold, an `int` counter would overflow before the loop finishes.

### Writing `main()`

`main()` is where we decide how many points to throw, call `montecarlo()`, and
turn the result into π.

```cpp
int main() {
    long long generatePts = 100000000; // the number of points we ask our simulation to sample
    long long numPts = 0;              // number of points inside our circle from the simulation
    double ourPi = 0;                  // our π approximation

    numPts = montecarlo(generatePts);
    ourPi = ((double)numPts / generatePts) * 4;
    std::cout << ourPi << "\n";
}
```

Pay attention to that `(double)`. Both `numPts` and `generatePts` are whole
numbers, and in C++ whole number divided by whole number gives a whole number
(the decimal just gets chopped off). Since `numPts` is always less than
`generatePts`, that division would give you **0** every time, and your π would be
0. Casting `numPts` to a `double` first makes C++ do real decimal division.

At the top of your file, include the libraries we used:

```cpp
#include <iostream> // for std::cout
#include <random>   // for the random number generator
```

(You don't need `math.h`, since we got rid of the square root!)

### Checkpoint: run it ✅

Compile and run from your project folder:

```bash
clang++ -std=c++17 -O2 main.cpp -o pi   # Mac (use g++ instead of clang++ on Linux/WSL)
./pi
```

You should see something close to `3.1415`.

> **Getting `Undefined symbols` errors?** Make sure you're compiling with
> `clang++` (or `g++`), not `clang` (or `gcc`). The versions without `++` are C
> compilers and won't link the C++ standard library. This is also the default
> build task VS Code sometimes sets up, so double-check `.vscode/tasks.json`.

### Try it out

* Change `generatePts` to `100`, then `10000`, then `100000000`. How many digits
  of π do you get right each time?
* Run it a few times with the same number of points. Do you get the same answer?
  Why or why not? (Hint: think about what `std::random_device` does.)

---

## 2. Making it Measurable

### 2a. I am speed.

Before we make our program faster, we need to measure what fast really means.
Later, we'll use Python to do the measuring for us.

We will need to call our code many times from different files and languages.
Going in manually every time to run the code isn't really efficient. So we will
make it so the code takes in input from the terminal. For example:

```bash
./pi 1000000000 42
```

The first part is our program's name (`./pi`), `1000000000` is passing along the
number of points, and `42` is our seed number for our random number generator.

To read those, `main()` needs two parameters:

```cpp
int main(int argc, char* argv[])
```

* `argc` is how many arguments were typed, including the program name.
* `argv` holds them as text. `argv[0]` is `./pi`, `argv[1]` is `1000000000`, and
  `argv[2]` is `42`.
* `std::stoll(argv[1])` converts text to a `long long`, and `std::stoul(argv[2])`
  converts text to an `unsigned`.

Always check `argc` before touching `argv`. If someone runs `./pi` with no
arguments and you read `argv[1]` anyway, your program crashes.

### 2b. Seed Input

Remember the "Try it out" question? `std::random_device` gives a different seed
every run, so you get a different answer every run. That sounds harmless, but it
makes bugs impossible to catch: if your answer changes, is it randomness or is
your code broken?

Instead, pass the seed in. Change your function to:

```cpp
long long montecarlo(long long numPoints, unsigned seed)
```

and seed the generator with it: `std::mt19937 gen(seed);`. Now the same inputs
always give the same output. You can delete the `std::random_device` line.

### 2c. Time Crunch

Now, we want to begin measuring how fast our base code runs, so just the
`montecarlo()` function. This gives us a benchmark to compare against our
parallelized `montecarlo()` function.

Begin by including the C++ `<chrono>` library (`#include <chrono>`). It has some
handy tools:

```cpp
auto start = std::chrono::steady_clock::now();
long long numPts = montecarlo(generatePts, seed);
auto end = std::chrono::steady_clock::now();

std::chrono::duration<double> elapsed = end - start;  // time between the two
double seconds = elapsed.count();                       // as a plain number
```

`now()` returns a special "time point" type, which is why we use `auto` instead of
writing out the type. Subtracting two time points gives a duration, and `.count()`
turns it into seconds.

### 2d. Print For The Machine

A Python script is going to read your output, so make it easy to parse: one line,
values separated by commas, in this order:

```
threads,n,hits,pi,error,seconds
1,100000000,78539012,3.14156048,3.217358979e-05,0.71
```

* `threads` is just `1` for now. We'll fill it in properly in Section 3.
* `error` is how far off we are: $|\pi_{\text{ours}} - \pi|$. Use `std::abs()`
  from `<cmath>`, and define the real value yourself:
  `const double PI = 3.14159265358979323846;`
* Use `std::setprecision(10)` from `<iomanip>` before printing. The default only
  shows 6 digits, which isn't enough to see our error.
* Each value needs its own `<<` with a `","` between them:
  `std::cout << a << "," << b << "\n";`. Writing `std::cout << a, b;` compiles,
  but only prints `a`!
* Error messages (like the usage message) go to `std::cerr`, not `std::cout`, so
  they don't get mixed into the output Python reads. Return `1` from `main()` on
  an error: a nonzero exit code tells scripts that the run failed.

**Simple check:** compile, then run it with no arguments, then twice with the
same arguments:

```bash
clang++ -std=c++17 -O2 main.cpp -o pi
./pi                    # should print the usage message, not crash
./pi 100000000 42       # run this twice
```

Both runs of `./pi 100000000 42` should print identical lines (except possibly the
time), with π around 3.1415. Write down the time: that's your **T₁**, the baseline
everything else gets compared to.

> **Always compile with `-O2`.** It turns on the compiler's optimizations. Timing
> unoptimized code is meaningless, because the optimizer can change runtime
> several-fold. Everyone in the club should benchmark with the same flags.

---

## 3. OpenMP Parallelization

Let's think about what our program actually does. It throws N darts, and each
dart is checked on its own. Dart #500 doesn't care where dart #499 landed. That
means we can split the darts into piles, hand each pile to a different core, and
add up the hits at the end.

That's the whole strategy, and it has three parts you'll see in almost every
parallel program:

1. **Decomposition:** split the work into chunks, one per worker.
2. **Independent work:** each worker counts hits in its own chunk without talking
   to anyone.
3. **Reduction:** combine the partial results into one answer. Here that's a sum:
   $\text{total} = \text{hits}_0 + \text{hits}_1 + \cdots + \text{hits}_{P-1}$.

Some vocabulary:

| Term | What it means |
| --- | --- |
| **Node** | One computer in a cluster, with its own CPUs and memory |
| **Core** | One processing unit on a CPU; it does one thing at a time |
| **Process** | A running program with its own private memory |
| **Thread** | A worker inside a process that shares that process's memory |
| **OpenMP** | A standard way to split C/C++ work across the threads/cores of one machine |

Some tools you will be using:

| Tool | What it does |
| --- | --- |
| `#include <omp.h>` | Gives you the OpenMP functions below |
| `#pragma omp parallel` | Runs the following `{ }` block on a team of threads |
| `#pragma omp for` | Goes right above a `for` loop inside a parallel region; splits the loop's iterations among the threads |
| `reduction(+:var)` | Added to the `parallel` line; gives each thread a private copy of `var` and adds them all up at the end |
| `omp_get_thread_num()` | This thread's ID number, from 0 to P−1 |
| `omp_get_max_threads()` | How many threads a parallel region will use |
| `OMP_NUM_THREADS` | Environment variable that sets the thread count without recompiling |
| `-fopenmp` | Compiler flag that turns OpenMP on |

[Video that visualizes it well](https://www.youtube.com/shorts/0jZKw74jDnY)

This is also why `montecarlo()` takes the number of points as its input: once we
parallelize, each core can be handed its own share of the points.

[Read through this article](https://tildesites.bowdoin.edu/~ltoma/teaching/cs3225-GIS/fall17/Lectures/openmp.html)
to understand OpenMP at a high level and how it is implemented.

As said in the link above, we need to use the pragma to make our child threads:

```cpp
#pragma omp parallel
{

}
```

> **Syntax gotcha:** the `#pragma` has to be alone on its line, and the `{` goes on
> the **next** line. Writing `#pragma omp parallel{` on one line won't work.

A common misconception would be to put this right under our function header and
stop there:

```
function() {
    #pragma omp parallel reduction(+:inCircle)
    {
        ... code
    }
    return
}
```

On its own, this would be very inefficient and lead us to the wrong answer.
`#pragma omp parallel` just tells **every** thread to run the whole block.
Parallelizing entails splitting up a hard problem into chunks and combining the
results to solve the overall problem. Here, you're just running the entire hard
problem over and over again on different threads, introducing complexity and time
(and π comes out several times too big).

Instead, we need to tell OpenMP which part to split up. What part of the code are
we doing lots of small calculations in? Put `#pragma omp for` directly above it,
inside the parallel region, so each thread only does its own share.

Another question to consider: why does each thread get its own generator with its
own seed? A generator has internal state that changes every time you draw a
number, so it can't be shared (Section 4 explains why). And if every thread used
the same seed, they'd all draw the exact same darts: you'd do 8 times the work and
learn nothing new. Seeding with `seed + tid` (where `tid` is
`omp_get_thread_num()`) gives each thread a different stream. That means each
thread should create its generator **inside** the parallel region, but **before**
the loop. Declare `x` and `y` inside the loop for the same reason.

Then, in `main()`:

* `#include <omp.h>` at the top.
* Replace the hard-coded `1` in your output with `omp_get_max_threads()`.

Compile with OpenMP turned on:

```bash
# Mac (Homebrew LLVM, from Pre-Code Stuff)
/opt/homebrew/opt/llvm/bin/clang++ -std=c++17 -O2 -fopenmp main.cpp -o pi

# Linux / WSL / the cluster
g++ -std=c++17 -O2 -fopenmp main.cpp -o pi
```

Once that part is done, congrats! You parallelized a program.

Set the number of threads when you run it:

```bash
OMP_NUM_THREADS=1 ./pi 1000000000 42
OMP_NUM_THREADS=4 ./pi 1000000000 42
```

### Checkpoint: parallel ✅

* With `OMP_NUM_THREADS=1`, your output should match your Section 2 version
  exactly for the same seed. (Thread 0's seed is `seed + 0`, so it draws the same
  darts as before.)
* With 4 threads, π should still be about 3.1416, the first column should say `4`,
  and the time should be roughly a quarter of T₁.

One thing that is especially dangerous about parallel programs is **race
conditions**. Your program will run completely fine with 0 errors in the code, but
you will still get the wrong answer.

Race conditions happen when two threads try to update a variable at the same time,
giving an error or an improper update.

---

## 4. Handling Race Conditions

### Why `inCircle++` isn't safe

`inCircle++` looks like one step, but the CPU actually does three:

1. **Read** the current value of `inCircle` from memory
2. **Add** 1 to it
3. **Write** the new value back to memory

If two threads read the same value at the same moment, they both write back the
same result, and one hit is lost. See it for yourself: remove
`reduction(+:inCircle)` from your `#pragma omp parallel` line, recompile, and run
it 3 times with 8 threads and the same seed:

```bash
OMP_NUM_THREADS=8 ./pi 100000000 42
```

You should see a wrong π that changes every run, even though nothing about the
input changed. That "different answer with the same seed" is the fingerprint of a
race condition, and it's exactly why we made the seed an input in Section 2.

### Sneaky races

`inCircle` is the obvious one, but there are two sneakier races hiding in this
program:

* **Shared `x` and `y`.** In Section 1, we declared `x`, `y`, and `sumOfSq` at the
  top of the function. Variables declared before a parallel region are **shared**
  by default. So if you keep them there, every thread writes its x into the same
  variable, and thread A can end up testing thread B's x with its own y. Fix:
  declare them inside the loop, which makes them private to each thread.
* **A shared generator.** If you create `gen` before the parallel region, every
  thread draws from the same generator and races on its internal state. You get
  corrupted or repeated numbers. Fix: create it inside the parallel region, one per
  thread.

The rule of thumb: **if a thread writes to it, it should be private to that
thread.**

### Corrections

| Fix | How it works |
| --- | --- |
| `#pragma omp critical` above `inCircle++` | Only one thread at a time is allowed to run that line. Everyone else waits in line |
| `#pragma omp atomic` above `inCircle++` | The hardware makes the read-add-write happen as one unbreakable step |
| `reduction(+:inCircle)` | Each thread counts privately, then the totals are added once at the very end |

To try `critical` or `atomic`, remove the `reduction` clause and put the pragma
directly above the increment:

```cpp
if (x*x + y*y <= radius*radius) {
    #pragma omp atomic
    inCircle++;
}
```

**Exercise:** time all three versions with `OMP_NUM_THREADS=8` and N = 10⁸. Before
you run them, predict which will be fastest and slowest.

What you'll likely find: `critical` and `atomic` are correct but slow, often slower
than just using 1 thread. Every hit forces the threads to line up and take turns on
the same variable, so they spend their time waiting instead of working. `reduction`
is fast because the threads never touch a shared variable during the loop.

Two big lessons from this:

1. **Correct isn't automatically fast.** A parallel program can be perfectly right
   and still slower than the serial version.
2. **The best fix for sharing is to not share.** Give each thread its own copy and
   combine at the end. You'll see this idea over and over in HPC.

Put the `reduction` back before moving on.

Great! You have done the meat of the onboarding. You turned a problem into
bite-sized chunks you can run in parallel to solve.

The biggest aspect of running code like this, especially on supercomputers, is
telling the supercomputer **how to run it**. Supercomputers have many users at the
same time to manage, with much, MUCH more compute than your average laptop or PC.

---

## 5. SLURM Job Submission

Per RCAC, cluster access has been approved for us, but there are logistics they
have to handle to give us that access. This section will still be useful to go
through and program for job submission once we have access.

### Logging in

Clusters don't have a screen or a desktop. You connect over the terminal with
`ssh`:

```bash
ssh <your_purdue_username>@<cluster>.rcac.purdue.edu
```

An officer will tell you which cluster to use. You'll log in with your Purdue
credentials and approve a two-factor prompt. Most clusters also have a web
dashboard (Open OnDemand) where you can browse files, upload code, and open a
terminal in your browser.

Clusters use a scheduler called **SLURM** to decide whose job runs where and when.
We'll write a job script that requests cores, runs our program, and saves the
output.

We'll also cover the basics of getting around on a cluster: navigating the
dashboard, and Linux commands like `cd`, `ls`, and viewing files.

### Getting around: Linux basics

Everything on the cluster happens in the terminal. Here's what you'll use most:

| Command | What it does | Example |
| --- | --- | --- |
| `pwd` | Print where you are | `pwd` |
| `ls` | List files in the current folder (`-l` for details) | `ls -l` |
| `cd` | Change folder (`..` goes up one, `~` goes home) | `cd pi_project` |
| `mkdir` | Make a folder | `mkdir pi_project` |
| `cp` / `mv` | Copy / move (or rename) a file | `mv old.cpp main.cpp` |
| `rm` | Delete a file. **There's no trash can!** | `rm pi` |
| `cat` / `less` | Print a whole file / scroll through it (`q` to quit) | `less results.csv` |
| `nano` | Simple text editor in the terminal | `nano main.cpp` |
| `scp` | Copy files between your laptop and the cluster (run it on your **laptop**) | `scp main.cpp user@<cluster>.rcac.purdue.edu:~/pi_project/` |

### Login nodes vs. compute nodes

When you `ssh` in, you land on a **login node**. It's shared by everyone logged in
at that moment. Editing files and compiling there is fine. **Running your program
there is not**: you'll slow everyone down, and your timings will be meaningless
because you're competing with other users.

Real work goes to **compute nodes**, and to get one, you ask SLURM. SLURM is the
cluster's scheduler: you tell it what resources you need, it puts your job in a
queue, and it runs the job once those resources are free.

### Setting up on the cluster

1. Get your code onto the cluster (`scp`, `git clone`, or upload through the
   dashboard).
2. Load a compiler. Clusters manage software with **modules**: run `module avail`
   to see what's installed, then `module load gcc`.
3. Compile on the login node (this is fine):

   ```bash
   g++ -std=c++17 -O2 -fopenmp main.cpp -o pi
   ```

### Your first job script

A job script is a bash script with special `#SBATCH` comments at the top. SLURM
reads those lines to decide what to give you. Make a file called `pi_test.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=pi_test
#SBATCH --account=<your_account>        # ask an officer
#SBATCH --partition=<partition_name>    # ask an officer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:10:00
#SBATCH --output=pi_test_%j.out

module load gcc

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_PROC_BIND=close
export OMP_PLACES=cores

./pi 1000000000 42
```

What each part means:

| Line | Meaning |
| --- | --- |
| `--account`, `--partition` | Which allocation gets charged, and which group of nodes to use |
| `--nodes=1` | One machine. OpenMP can't span multiple machines |
| `--ntasks=1` + `--cpus-per-task=16` | One process with 16 cores reserved for its threads. This is the OpenMP setup |
| `--time` | Maximum run time. Your job gets killed if it goes over, but shorter requests often start sooner |
| `--output` | Where everything your program prints goes. `%j` becomes the job's ID number |
| `$SLURM_CPUS_PER_TASK` | SLURM fills this in with the core count you asked for, so you never use more threads than you have |
| `OMP_PROC_BIND`, `OMP_PLACES` | **Pin** each thread to one core, so the operating system can't shuffle them around mid-run and add noise |

### Commands you'll use

| Command | What it does |
| --- | --- |
| `sbatch pi_test.sh` | Submit the job. It prints a job ID |
| `squeue -u $USER` | List your jobs. `PD` = pending (waiting in line), `R` = running |
| `scancel <jobid>` | Cancel a job |
| `sacct -j <jobid>` | Show a finished job's state and run time |
| `cat pi_test_<jobid>.out` | Read your job's output |

### Checkpoint: first cluster run ✅

Your job finishes with state `COMPLETED` in `sacct`, and the `.out` file shows a
line starting with `16,` and a π around 3.14159. Compare the time to your laptop!

---

## 6. Data Analysis

Finally, we'll look at what our results actually tell us: how much faster our
program gets as we add cores, and how the accuracy of our π approximation improves
as we throw more points. This is the more complicated code / part of
supercomputing, but it is extremely important.

### Step 1: Measure it by hand

First, do it yourself so you know exactly what the numbers mean. Run your program
with 1, 2, and 4 threads, using the same number of darts each time:

```bash
OMP_NUM_THREADS=1 ./pi 1000000000 42
OMP_NUM_THREADS=2 ./pi 1000000000 42
OMP_NUM_THREADS=4 ./pi 1000000000 42
```

The last number on each line is the time in seconds. Copy this table into your
notes and fill in the Time column:

| Threads | Time (s) | Speedup | Efficiency |
| --- | --- | --- | --- |
| 1 | | 1.0 | 100% |
| 2 | | | |
| 4 | | | |

### Step 2: Speedup and efficiency

**Speedup** is how many times faster the program got. Divide the 1-thread time by
the new time:

$$\text{Speedup} = \frac{\text{time on 1 thread}}{\text{time on } P \text{ threads}}$$

For example, if 1 thread takes 8 seconds and 4 threads take 2.5 seconds:

$$\text{Speedup} = \frac{8}{2.5} = 3.2$$

So 4 threads made it 3.2 times faster.

**Efficiency** tells you how well each thread pulled its weight. Divide the speedup
by the number of threads:

$$\text{Efficiency} = \frac{\text{Speedup}}{P} = \frac{3.2}{4} = 0.8 = 80\%$$

Think of it like painting a fence with friends. If 4 people paint it 4 times
faster, everyone is doing a full share of the work: 100% efficiency. If 4 people
only paint it 3.2 times faster, some time is being lost somewhere (people getting
in each other's way, waiting for paint): 80% efficiency.

Now fill in the Speedup and Efficiency columns of your table. **Perfect** would be a
speedup of 2 with 2 threads and 4 with 4 threads (100% efficiency). How close did
you get?

### Step 3: Let Python do the runs

Doing this by hand works, but it gets tedious with more thread counts, and there's
another problem: **timing is noisy.** Run the same command twice and you'll get
slightly different times, because your computer is doing other things in the
background. The fix is to run each one a few times and take the **median** (the
middle value), which ignores the occasional weird run.

That's a lot of runs, so let's have Python do them. We'll build the script one
piece at a time, and you'll run each piece before adding the next. Make a file
called `sweep.py` in the same folder as your `pi` program.

> **One rule:** Python only *runs* your program and makes the plot. The darts are
> still thrown in C++. A Python loop would be around 50 to 100 times slower.

#### Piece 1: Run your program from Python

Put this in `sweep.py`:

```python
import subprocess

result = subprocess.run(["./pi", "1000000", "42"], capture_output=True, text=True)
print(result.stdout)
```

Run it with `python3 sweep.py`. You should see the same kind of line `./pi` prints
in the terminal, like `1,1000000,785398,3.141592,...`.

What each part does:

* `import subprocess` loads Python's tool for running terminal commands.
* `subprocess.run([...])` runs a command. You give it the command as a list of
  words: `["./pi", "1000000", "42"]` is the same as typing `./pi 1000000 42`.
  Every word has to be text (in quotes), even the numbers.
* `capture_output=True` tells Python to *save* what the program prints instead of
  showing it on the screen.
* `text=True` gives you that output as normal text instead of raw bytes.
* `result.stdout` is the saved output. ("stdout" means "standard output," which is
  just where `std::cout` sends things.)

#### Piece 2: Pull out the time

We only care about the last number, the time. Add these lines to the bottom:

```python
line = result.stdout.strip()   # remove the newline at the end
values = line.split(",")       # chop the line into a list at each comma
seconds = float(values[-1])    # take the last item and turn it into a number
print(seconds)
```

* `.strip()` removes the invisible newline character (`\n`) at the end.
* `.split(",")` turns `"1,1000000,785398,3.14,0.0001,0.004"` into a list:
  `["1", "1000000", "785398", "3.14", "0.0001", "0.004"]`.
* `values[-1]` means "the last item in the list." Negative indexes count from the
  end: `-1` is the last, `-2` is second to last, and so on.
* `float(...)` turns the text `"0.004"` into the number `0.004`, so we can do math
  with it.

Run it again. Now it should print just the time.

#### Piece 3: Choose how many threads

In the terminal, we set the thread count by typing `OMP_NUM_THREADS=4` in front of
the command. In Python, we do it with the `env` argument. Replace your
`subprocess.run` line with these, and add `import os` at the top:

```python
env = {**os.environ, "OMP_NUM_THREADS": "4"}
result = subprocess.run(["./pi", "1000000", "42"],
                        capture_output=True, text=True, env=env)
```

* `os.environ` holds your **environment variables**: settings your terminal passes
  to every program it runs. `OMP_NUM_THREADS` is one of them.
* `{**os.environ, "OMP_NUM_THREADS": "4"}` makes a copy of all your current
  settings and adds `OMP_NUM_THREADS = 4` on top. (The `**` means "copy everything
  from this dictionary into the new one.")
* `env=env` hands those settings to `./pi`. Same as typing
  `OMP_NUM_THREADS=4 ./pi 1000000 42`.

Run it. The full output line should now start with `4,`.

#### Piece 4: Set up the experiment

Now that the pieces work, let's put the settings in one place at the top of the
file, so they're easy to change later:

```python
N = 1000000000           # number of darts
SEED = 42
THREADS = [1, 2, 4, 8]   # thread counts to test
REPEATS = 3              # how many times to run each one
```

Names in ALL CAPS are a Python habit for "settings that don't change while the
program runs." If your laptop has fewer than 8 cores, take 8 out of `THREADS`.

#### Piece 5: Run every thread count, a few times each

This is the main loop. Replace your test code (everything after the settings) with
this:

```python
times = []                      # will hold one median time per thread count

for t in THREADS:               # t = 1, then 2, then 4, then 8
    env = {**os.environ, "OMP_NUM_THREADS": str(t)}
    runs = []                   # the times for this thread count

    for _ in range(REPEATS):    # do this REPEATS times
        result = subprocess.run(["./pi", str(N), str(SEED)],
                                capture_output=True, text=True, env=env)
        seconds = float(result.stdout.strip().split(",")[-1])
        runs.append(seconds)

    times.append(statistics.median(runs))
```

Add `import statistics` at the top. Here's what's going on:

* There are **two loops, one inside the other.** The outer loop picks a thread
  count. The inner loop runs the program `REPEATS` times with that thread count. So
  with 4 thread counts and 3 repeats, `./pi` runs 12 times in total.
* `str(t)`, `str(N)`, `str(SEED)` turn numbers into text, because commands and
  environment variables only take text.
* `for _ in range(REPEATS)` runs the inner loop 3 times. The `_` is a name for a
  loop variable we don't actually use; we just want to repeat.
* `result.stdout.strip().split(",")[-1]` is Piece 2 squished into one line.
* `runs.append(seconds)` adds each time to the end of the `runs` list.
* `statistics.median(runs)` picks the middle value. For `[2.31, 2.28, 2.95]`
  that's `2.31`, so the weird slow run (`2.95`) doesn't throw off our result.

After the loop, `times` has one number per thread count, like `[7.9, 4.0, 2.1, 1.2]`.

#### Piece 6: Calculate speedup and efficiency

Same math as your hand-made table. Add this below the loop:

```python
speedups = []

for t, time in zip(THREADS, times):
    speedup = times[0] / time
    speedups.append(speedup)
    print(f"{t} threads: {time:.2f} s, speedup {speedup:.2f}, efficiency {100 * speedup / t:.0f}%")
```

* `zip(THREADS, times)` walks through both lists side by side: first `(1, 7.9)`,
  then `(2, 4.0)`, and so on. Each pair gets unpacked into `t` and `time`.
* `times[0]` is the 1-thread time, so `times[0] / time` is the speedup formula from
  Step 2.
* The `f"..."` is an **f-string**: anything inside `{ }` gets replaced by its
  value. `:.2f` means "show 2 decimal places," and `:.0f` means "round to a whole
  number."

Run the script now. You should see a few lines like:

```
1 threads: 7.90 s, speedup 1.00, efficiency 100%
2 threads: 4.00 s, speedup 1.98, efficiency 99%
```

#### Piece 7: Make the plot

Finally, draw speedup against threads, with a dashed "perfect" line to compare
against. Add these imports at the very top of the file:

```python
import matplotlib
matplotlib.use("Agg")  # save the plot to a file instead of opening a window
import matplotlib.pyplot as plt
```

And this at the very bottom:

```python
plt.plot(THREADS, speedups, "o-", label="measured")
plt.plot(THREADS, THREADS, "--", color="gray", label="perfect")
plt.xlabel("threads")
plt.ylabel("speedup")
plt.title("How much faster with more threads?")
plt.legend()
plt.savefig("speedup.png", dpi=150)
print("Saved speedup.png")
```

* `matplotlib` is Python's most common plotting library. `matplotlib.use("Agg")`
  makes it save images instead of trying to open a window, which matters on the
  cluster because it has no screen.
* `plt.plot(x_values, y_values, ...)` draws a line. `"o-"` means dots connected by
  a solid line; `"--"` means a dashed line.
* The "perfect" line plots `THREADS` against itself: 2 threads → speedup 2,
  4 threads → speedup 4. That's what 100% efficiency would look like.
* `label=...` and `plt.legend()` add the little key that says which line is which.
* `plt.savefig(...)` saves the plot as an image. `dpi=150` makes it sharp.

#### The whole script

Here's everything put together, to check your file against:

```python
import os
import statistics
import subprocess

import matplotlib
matplotlib.use("Agg")  # save the plot to a file instead of opening a window
import matplotlib.pyplot as plt

N = 1000000000           # number of darts
SEED = 42
THREADS = [1, 2, 4, 8]   # thread counts to test
REPEATS = 3              # how many times to run each one

# Run ./pi at each thread count, a few times each, and keep the median time
times = []
for t in THREADS:
    env = {**os.environ, "OMP_NUM_THREADS": str(t)}
    runs = []
    for _ in range(REPEATS):
        result = subprocess.run(["./pi", str(N), str(SEED)],
                                capture_output=True, text=True, env=env)
        seconds = float(result.stdout.strip().split(",")[-1])
        runs.append(seconds)
    times.append(statistics.median(runs))

# Speedup and efficiency, exactly like your table
speedups = []
for t, time in zip(THREADS, times):
    speedup = times[0] / time
    speedups.append(speedup)
    print(f"{t} threads: {time:.2f} s, speedup {speedup:.2f}, efficiency {100 * speedup / t:.0f}%")

# Plot measured speedup against perfect speedup
plt.plot(THREADS, speedups, "o-", label="measured")
plt.plot(THREADS, THREADS, "--", color="gray", label="perfect")
plt.xlabel("threads")
plt.ylabel("speedup")
plt.title("How much faster with more threads?")
plt.legend()
plt.savefig("speedup.png", dpi=150)
print("Saved speedup.png")
```

Run it with `python3 sweep.py` and open `speedup.png`. It takes a minute or two,
since it runs `./pi` 12 times. Do the numbers for 1, 2, and 4 threads match your
hand-made table?

### Step 4: Run it on the cluster

Your laptop only goes up to about 8 threads. A cluster node can go to 64 or more,
which is where things get interesting. Change the list in `sweep.py`:

```python
THREADS = [1, 2, 4, 8, 16, 32, 64]
```

Then make a job script called `scaling.sh`, just like in Section 5:

```bash
#!/bin/bash
#SBATCH --job-name=pi_scaling
#SBATCH --account=<your_account>
#SBATCH --partition=<partition_name>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:30:00
#SBATCH --output=scaling_%j.out

module load gcc python

export OMP_PROC_BIND=close
export OMP_PLACES=cores

python3 sweep.py
```

Submit it with `sbatch scaling.sh`. When it finishes, the table will be in
`scaling_<jobid>.out`, and `speedup.png` will be in your folder. Copy the plot to
your laptop (with `scp` or the dashboard) to look at it.

If `import matplotlib` fails on the cluster, run `pip install --user matplotlib` on
the login node once, then submit again.

### Step 5: Read your plot

Your measured line will probably follow the "perfect" line for a while, then fall
below it. That's normal! Part of HPC is explaining *why*. The usual reasons:

| What you see | Why |
| --- | --- |
| More threads barely helps, or makes it slower | Not enough darts. Starting threads takes time, and with too little work, that overhead wins. Use at least $10^9$ darts |
| On a Mac, the line flattens partway | Apple chips have fast cores and slow cores. Once the fast ones are used up, extra threads add less |
| Efficiency is a bit under 100% even at 2 threads | When only 1 core is busy, the chip speeds it up a little. So the 1-thread time is slightly "too good" |
| Times jump around between runs | Something else was using the computer. This is why we take the median, and why you never run tests on the login node |
| Efficiency over 100% | Usually just noise from a 1-thread run that happened to be slow. Try more darts or more repeats |

### Questions to answer

1. What was your speedup and efficiency at the highest thread count?
2. At what thread count did your line first fall noticeably below "perfect"? Which
   reason from the table do you think explains it?
3. How did your laptop's results compare to the cluster's?

### Going further (optional)

Finished early? Try these.

**How accurate is π?** Run with 1 thread and $10^4$, $10^6$, and $10^8$ darts, and
look at the error column. Each time you throw 100 times more darts, the error only
shrinks about 10 times. In general, the error shrinks like:

$$\text{error} \approx \frac{1}{\sqrt{N}}$$

That means every extra correct digit of π costs 100 times more darts. Monte Carlo
is simple and parallelizes beautifully, but it gets accurate slowly.

**Why can't speedup go on forever?** Back to the fence: suppose before anyone can
paint, one person has to drive to the store for paint, and that takes an hour.
Adding painters makes the painting faster, but the drive always takes an hour. The
part of a program that can't be split up works the same way, and it puts a ceiling
on your speedup. This is called **Amdahl's Law**. If a fraction $s$ of the program
can't be split up, the best possible speedup on $P$ threads is:

$$\text{Speedup}_{\max} = \frac{1}{s + \frac{1-s}{P}}$$

For example, if just 5% of a program can't be split ($s = 0.05$), then even with
infinite threads the second term goes to 0, and:

$$\text{Speedup}_{\max} = \frac{1}{0.05} = 20$$

No matter how many cores you add, that program never runs more than 20 times
faster. Our π program is almost 100% splittable, which is why it scales so well.

**Bigger problem, same time?** So far we kept the number of darts the same and
added threads. Instead, try giving each thread the same amount of work: run
$10^8$ darts on 1 thread, $2 \times 10^8$ on 2 threads, $4 \times 10^8$ on 4
threads, and so on. If the time stays about the same, your program handles bigger
problems well. This is called **weak scaling** (what we did before is **strong
scaling**).

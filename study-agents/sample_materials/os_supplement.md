# Operating Systems - Supplementary Handout

## File Systems
A file system organises data on storage into files and directories. A directory maps file names to file control blocks (inodes in Unix-like systems).
An inode stores the file's metadata such as size, owner, permissions and pointers to its data blocks, but it does not store the file name.

## Disk Scheduling
Disk scheduling algorithms order pending disk requests to reduce seek time. SSTF (Shortest Seek Time First) serves the request closest to the current head position,
which can starve distant requests. The SCAN (elevator) algorithm moves the head in one direction serving requests until it reaches the end, then reverses.

## Thrashing
Thrashing occurs when a process spends more time paging than executing. It happens when the number of frames allocated to a process is too small for its working set.
The working-set model reduces thrashing by ensuring each process has enough frames for its recently referenced pages.

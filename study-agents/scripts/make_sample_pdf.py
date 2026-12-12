"""Generates sample_materials/os_lecture_notes.pdf (3 pages, numbered headings -> section metadata)."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "sample_materials" / "os_lecture_notes.pdf"

PAGES = [
    [("1. Process Scheduling", [
        "A process is a program in execution. The operating system keeps a Process Control Block (PCB) for every process; "
        "the PCB stores the process state, program counter, CPU registers and memory-management information.",
        "A process moves between the states new, ready, running, waiting and terminated. The short-term scheduler (CPU scheduler) "
        "selects which process in the ready queue runs next on the CPU.",
        "A context switch is the act of saving the state of the running process and loading the saved state of the next process. "
        "Context switching is pure overhead because the system does no useful work while switching."]),
     ("2. Scheduling Algorithms", [
        "First-Come, First-Served (FCFS) runs processes in order of arrival. It is simple but suffers from the convoy effect, "
        "where short processes wait behind one long process.",
        "Shortest Job First (SJF) picks the process with the smallest next CPU burst. SJF is provably optimal for minimising "
        "average waiting time, but the length of the next burst is not known in advance and must be predicted."])],
    [("2. Scheduling Algorithms (continued)", [
        "Round Robin (RR) gives each process a fixed time quantum, typically 10 to 100 milliseconds, and cycles through the ready queue. "
        "If the quantum is very large, Round Robin degenerates into FCFS; if it is very small, context-switch overhead dominates.",
        "Priority scheduling runs the process with the highest priority. Its main problem is starvation of low-priority processes, "
        "which is solved by aging: gradually increasing the priority of processes that wait for a long time."]),
     ("3. Memory Management", [
        "Paging divides physical memory into fixed-size blocks called frames and logical memory into blocks of the same size called pages. "
        "A page table maps each page number to a frame number. Paging eliminates external fragmentation but can cause internal fragmentation.",
        "The Translation Lookaside Buffer (TLB) is a small, fast hardware cache of recent page-table entries. A TLB hit avoids an "
        "extra memory access to read the page table.",
        "Virtual memory lets a process run even if only part of it is in physical memory. A page fault occurs when a process accesses "
        "a page that is not currently in memory, and the operating system must load it from disk."])],
    [("4. Deadlocks", [
        "A deadlock is a situation in which a set of processes are blocked because each process holds a resource and waits for "
        "a resource held by another process in the set.",
        "Four conditions must hold simultaneously for a deadlock to occur (the Coffman conditions): mutual exclusion, hold and wait, "
        "no preemption, and circular wait. Removing any one of these conditions prevents deadlock.",
        "Deadlock avoidance uses advance information about resource needs. The Banker's algorithm grants a request only if the "
        "resulting state is safe, meaning there exists a sequence in which every process can finish."]),
     ("5. Synchronization", [
        "A race condition occurs when the outcome of execution depends on the order in which concurrent processes access shared data. "
        "A critical section is a code segment that accesses shared data and must not be executed by more than one process at a time.",
        "A semaphore is an integer variable accessed only through two atomic operations, wait (P) and signal (V). A binary semaphore "
        "takes the values 0 and 1 and can be used as a mutex lock."])],
]

def main():
    ss = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, title="Operating Systems - Lecture Notes")
    story = []
    for i, page in enumerate(PAGES):
        if i:
            story.append(PageBreak())
        for heading, paras in page:
            story.append(Paragraph(heading, ss["Heading2"]))
            for p in paras:
                story.append(Paragraph(p, ss["BodyText"]))
                story.append(Spacer(1, 6))
    doc.build(story)
    print("wrote", OUT)

if __name__ == "__main__":
    main()

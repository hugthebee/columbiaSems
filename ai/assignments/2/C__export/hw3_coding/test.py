"""
test_agent.py -- local test harness for IntelligentAgent (NOT part of the submission).

Put it in the same folder as the skeleton files and IntelligentAgent.py, then:

    python3 test_agent.py                      # 10 full games, 2 workers
    python3 test_agent.py -n 30 -w 4           # 30 games on 4 processes
    python3 test_agent.py -n 6 -m 150          # quick check: cap each game at 150 moves
    python3 test_agent.py --agent MyOtherAgent # test IntelligentAgent from MyOtherAgent.py
    python3 test_agent.py --selfcheck          # verify the scoring formula and exit

It replays GameManager.start() without the display, enforces the same
per-turn CPU-time limit (process_time, 0.2s + 0.05s allowance), and reports
the FAQ Q3 score.

Optional but recommended: set `self.lastDepth = depth` in your getMove after
each completed depth, so this script can report the average search depth.
"""

import argparse
import importlib
import math
import os
import random
import statistics
import time
from collections import Counter
from multiprocessing import Pool

from Grid import Grid
from ComputerAI import ComputerAI

# Same constants as GameManager.py
PROB_TWO = 0.9
TIME_LIMIT = 0.2
ALLOWANCE = 0.05
MAX_TIME = TIME_LIMIT + ALLOWANCE

PLAYER_TURN, COMPUTER_TURN = 0, 1


def newTileValue():
    """2 with probability 0.9, else 4 (same rule as GameManager.getNewTileValue)."""
    return 2 if random.random() <= PROB_TWO else 4


def playGame(job):
    """Play one full game. Returns a dict of stats. Runs inside a worker process."""
    seed, maxMoves, agentModule = job
    random.seed(seed)

    module = importlib.import_module(agentModule)
    agent = module.IntelligentAgent()      # fresh agent per game
    computer = ComputerAI()
    grid = Grid(4)

    for _ in range(2):                     # two starting tiles
        grid.setCellValue(random.choice(grid.getAvailableCells()), newTileValue())

    result = {
        "seed": seed,
        "maxTile": 0,
        "moves": 0,
        "worstMove": 0.0,
        "depths": [],
        "status": "finished",
    }

    turn = PLAYER_TURN
    prevTime = time.process_time()

    while grid.canMove():
        if maxMoves and result["moves"] >= maxMoves:
            result["status"] = "capped"
            break

        gridCopy = grid.clone()            # the agent never sees the real grid

        if turn == PLAYER_TURN:
            t0 = time.process_time()
            move = agent.getMove(gridCopy)
            elapsed = time.process_time() - t0

            result["worstMove"] = max(result["worstMove"], elapsed)
            depth = getattr(agent, "finalDepth", None)
            if depth is not None:
                result["depths"].append(depth)

            # Stricter than GameManager: a move that changes nothing is also a bug
            if move is None or not (0 <= move < 4) or not grid.move(move):
                result["status"] = "INVALID MOVE (%r)" % (move,)
                break
            result["moves"] += 1
        else:
            cell = computer.getMove(gridCopy)
            if cell and grid.canInsert(cell):
                grid.setCellValue(cell, newTileValue())
            else:
                result["status"] = "INVALID COMPUTER MOVE"
                break

        # GameManager.updateAlarm(): the time between checks covers the agent's
        # move plus the board update plus the computer's turn.
        now = time.process_time()
        if now - prevTime > MAX_TIME:
            result["status"] = "TIMEOUT (%.0f ms turn)" % ((now - prevTime) * 1000)
            break
        prevTime = now

        turn = 1 - turn

    result["maxTile"] = grid.getMaxTile()
    return result


def score(tiles):
    """FAQ Q3: best 5 tiles -> 5 * sum(log2) - 162, clamped to 0..100."""
    top = sorted(tiles, reverse=True)[:5]
    return max(0.0, min(100.0, 5 * sum(math.log2(t) for t in top) - 162))


def gradedScore(tiles):
    """Mimic the grader: groups of 10 games, top 5 of each, averaged over groups."""
    if len(tiles) < 5:
        return None
    if len(tiles) < 10:
        return score(tiles)
    groups = [tiles[i:i + 10] for i in range(0, len(tiles) - 9, 10)]
    return statistics.mean(score(g) for g in groups)


def selfcheck():
    """Make sure the score formula reproduces the FAQ's examples."""
    cases = [
        ([512] * 5, 63),
        ([1024] * 5, 88),
        ([256] * 5, 38),
        ([512, 1024, 1024, 1024, 2048], 88),
        ([1024, 1024, 1024, 2048, 2048], 98),
        ([2, 2, 4, 4, 4], 0),
        ([1024, 1024, 2048, 2048, 4096], 100),
    ]
    ok = True
    for tiles, expected in cases:
        got = score(tiles)
        flag = "ok " if abs(got - expected) < 0.5 else "BAD"
        ok = ok and flag == "ok "
        print("  %s %-34s expected %3d  got %.1f" % (flag, tiles, expected, got))
    print("scoring formula OK" if ok else "scoring formula MISMATCH")
    return ok


def main():
    parser = argparse.ArgumentParser(description="Test harness for IntelligentAgent")
    parser.add_argument("-n", "--games", type=int, default=10, help="number of games (default 10)")
    parser.add_argument("-w", "--workers", type=int, default=2, help="parallel processes (default 2)")
    parser.add_argument("-m", "--max-moves", type=int, default=0,
                        help="cap player moves per game; 0 = play to the end (default)")
    parser.add_argument("-s", "--seed", type=int, default=0, help="first seed; game i uses seed+i")
    parser.add_argument("--agent", default="IntelligentAgent", help="module that defines IntelligentAgent")
    parser.add_argument("--selfcheck", action="store_true", help="verify the score formula and exit")
    args = parser.parse_args()

    if args.selfcheck:
        raise SystemExit(0 if selfcheck() else 1)

    workers = max(1, min(args.workers, os.cpu_count() or 1))
    jobs = [(args.seed + i, args.max_moves, args.agent) for i in range(args.games)]
    print("agent=%s  games=%d  workers=%d  max-moves=%s" %
          (args.agent, args.games, workers, args.max_moves or "none"))

    start = time.time()
    results = []
    with Pool(workers) as pool:
        for r in pool.imap(playGame, jobs):
            results.append(r)
            avgDepth = ("%.1f" % statistics.mean(r["depths"])) if r["depths"] else "n/a"
            print("seed %-4d tile %-6d moves %-5d worst %4.0f ms  avg depth %-4s %s" %
                  (r["seed"], r["maxTile"], r["moves"], r["worstMove"] * 1000, avgDepth, r["status"]))

    tiles = [r["maxTile"] for r in results]
    allDepths = [d for r in results for d in r["depths"]]
    bad = [r for r in results if r["status"].startswith(("INVALID", "TIMEOUT"))]

    print("\n--- summary (%.0fs wall time) ---" % (time.time() - start))
    print("tiles:", dict(sorted(Counter(tiles).items())))
    print("median tile: %d   best: %d" % (statistics.median(tiles), max(tiles)))
    print("worst single move: %.0f ms (limit 200 ms)" % (max(r["worstMove"] for r in results) * 1000))
    if allDepths:
        print("avg depth reached: %.2f   (min %d, max %d)" %
              (statistics.mean(allDepths), min(allDepths), max(allDepths)))
    else:
        print("avg depth: n/a (set self.lastDepth in getMove to see it)")
    print("games ended by TIMEOUT or INVALID move: %d / %d" % (len(bad), len(results)))

    if args.max_moves:
        print("score: not meaningful (games were capped at %d moves)" % args.max_moves)
    else:
        graded = gradedScore(tiles)
        if graded is None:
            print("score: need at least 5 games")
        else:
            note = "" if len(tiles) >= 10 else " (fewer than 10 games, best 5 used)"
            print("estimated grade: %.1f / 100%s" % (graded, note))


if __name__ == "__main__":
    main()
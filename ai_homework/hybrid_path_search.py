import os
import sys

# 临时指定 Qt 平台插件路径，绕过中文路径问题
plugin_path = r"D:\代码\python\Lib\site-packages\PyQt5\Qt5\plugins\platforms"
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = plugin_path
import sys
import time
import math
import heapq
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QTextEdit, QLabel)
from PyQt5.QtGui import QPainter, QColor, QPen, QBrush
from PyQt5.QtCore import Qt, QPointF, QSize


class GridMap:
    def __init__(self, size=25):
        self.size = size
        self.grid = np.zeros((size, size), dtype=int)

        # S形多拐角走廊障碍（留出通道，迫使路径多次折返）
        self.grid[6, 0:19] = 1      # 第一道横墙，右侧留口
        self.grid[11, 6:25] = 1     # 第二道横墙，左侧留口
        self.grid[16, 0:19] = 1     # 第三道横墙，右侧留口

        # 装饰性障碍块
        self.grid[2:4, 12:15] = 1
        self.grid[8:10, 12:15] = 1
        self.grid[19:21, 2:5] = 1

        self.start = (2, 2)
        self.goal = (22, 22)

    def is_valid(self, r, c):
        return (0 <= r < self.size and 0 <= c < self.size
                and self.grid[r, c] == 0)

    def line_clear(self, p1, p2):
        """检查两点连线是否不穿障碍物"""
        r0, c0 = p1
        r1, c1 = p2
        steps = max(abs(r1 - r0), abs(c1 - c0))
        if steps == 0:
            return True
        for i in range(steps + 1):
            r = int(round(r0 + (r1 - r0) * i / steps))
            c = int(round(c0 + (c1 - c0) * i / steps))
            if not self.is_valid(r, c):
                return False
        return True


class AStarSolver:
    def __init__(self, grid_map):
        self.map = grid_map

    def heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def search(self, start, goal):
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        steps = 0

        while open_set:
            _, current = heapq.heappop(open_set)
            steps += 1
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1], steps

            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (current[0] + dr, current[1] + dc)
                if self.map.is_valid(*neighbor):
                    tentative_g = g_score[current] + 1
                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        g_score[neighbor] = tentative_g
                        f = tentative_g + self.heuristic(neighbor, goal)
                        heapq.heappush(open_set, (f, neighbor))
                        came_from[neighbor] = current
        return [], 0


class HybridGASolver:
    """A* 骨干路径 + 遗传/可见性平滑优化（保证不穿墙）"""

    def __init__(self, grid_map, base_path):
        self.map = grid_map
        self.base_path = base_path

    def simplify_waypoints(self, path):
        if len(path) <= 2:
            return list(path)
        pts = [path[0]]
        for i in range(1, len(path) - 1):
            v1 = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
            v2 = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
            if v1 != v2:
                pts.append(path[i])
        pts.append(path[-1])
        return pts

    def path_length(self, waypoints):
        total = 0.0
        for i in range(len(waypoints) - 1):
            r1, c1 = waypoints[i]
            r2, c2 = waypoints[i + 1]
            total += math.hypot(r2 - r1, c2 - c1)
        return total

    def turns(self, waypoints):
        if len(waypoints) <= 2:
            return 0
        t = 0
        for i in range(1, len(waypoints) - 1):
            r0, c0 = waypoints[i - 1]
            r1, c1 = waypoints[i]
            r2, c2 = waypoints[i + 1]
            v1 = (r1 - r0, c1 - c0)
            v2 = (r2 - r1, c2 - c1)
            if v1 != v2:
                t += 1
        return t

    def fitness(self, waypoints):
        return self.path_length(waypoints) + self.turns(waypoints) * 1.2

    def optimize(self, generations=25, pop_size=20):
        if not self.base_path:
            return [], []

        base_pts = self.simplify_waypoints(self.base_path)
        best_pts = list(base_pts)
        best_score = self.fitness(best_pts)
        rng = np.random.default_rng(42)

        # 安全捷径压缩：若中间点可直接连通则跳过
        changed = True
        while changed:
            changed = False
            i = 0
            while i < len(best_pts) - 2:
                if self.map.line_clear(best_pts[i], best_pts[i + 2]):
                    best_pts.pop(i + 1)
                    changed = True
                else:
                    i += 1

        # 遗传局部微调：在中点附近搜索可行更短拐点
        for _ in range(generations):
            for _ in range(pop_size):
                if len(best_pts) <= 2:
                    break
                idx = int(rng.integers(1, len(best_pts) - 1))
                prev_pt = best_pts[idx - 1]
                next_pt = best_pts[idx + 1]
                cur = best_pts[idx]
                # 在邻域采样候选点
                nr = int(np.clip(cur[0] + rng.integers(-2, 3), 0, self.map.size - 1))
                nc = int(np.clip(cur[1] + rng.integers(-2, 3), 0, self.map.size - 1))
                cand_pt = (nr, nc)
                if (self.map.is_valid(nr, nc)
                        and self.map.line_clear(prev_pt, cand_pt)
                        and self.map.line_clear(cand_pt, next_pt)):
                    cand_pts = list(best_pts)
                    cand_pts[idx] = cand_pt
                    score = self.fitness(cand_pts)
                    if score < best_score:
                        best_score = score
                        best_pts = cand_pts

        return best_pts, self.base_path


class CanvasWidget(QWidget):
    def __init__(self, grid_map, cell_size=22):
        super().__init__()
        self.map = grid_map
        self.cell_size = cell_size
        self.astar_path = []
        self.hybrid_waypoints = []
        self.setFixedSize(QSize(self.map.size * cell_size,
                                self.map.size * cell_size))

    def sizeHint(self):
        return QSize(self.map.size * self.cell_size,
                     self.map.size * self.cell_size)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        cs = self.cell_size

        # 1. 绘制网格与障碍物
        for r in range(self.map.size):
            for c in range(self.map.size):
                rect_x = c * cs
                rect_y = r * cs
                if self.map.grid[r, c] == 1:
                    painter.fillRect(rect_x, rect_y, cs, cs, QColor("#2C3E50"))
                else:
                    painter.fillRect(rect_x, rect_y, cs, cs, QColor("#F8FAFC"))
                painter.setPen(QPen(QColor("#E2E8F0"), 1))
                painter.drawRect(rect_x, rect_y, cs, cs)

        # 2. 起点与终点
        sr, sc = self.map.start
        gr, gc = self.map.goal
        painter.fillRect(sc * cs, sr * cs, cs, cs, QColor("#10B981"))
        painter.fillRect(gc * cs, gr * cs, cs, cs, QColor("#EF4444"))

        # 3. 传统 A* 路径（蓝色实线）
        if self.astar_path:
            pen = QPen(QColor("#2563EB"), 3)
            painter.setPen(pen)
            for i in range(len(self.astar_path) - 1):
                x1 = self.astar_path[i][1] * cs + cs / 2
                y1 = self.astar_path[i][0] * cs + cs / 2
                x2 = self.astar_path[i + 1][1] * cs + cs / 2
                y2 = self.astar_path[i + 1][0] * cs + cs / 2
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # 4. 混合优化路径（橙色虚线+拐点）
        if self.hybrid_waypoints:
            pen = QPen(QColor("#F59E0B"), 4, Qt.DashLine)
            painter.setPen(pen)
            for i in range(len(self.hybrid_waypoints) - 1):
                x1 = self.hybrid_waypoints[i][1] * cs + cs / 2
                y1 = self.hybrid_waypoints[i][0] * cs + cs / 2
                x2 = self.hybrid_waypoints[i + 1][1] * cs + cs / 2
                y2 = self.hybrid_waypoints[i + 1][0] * cs + cs / 2
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

            painter.setBrush(QBrush(QColor("#D97706")))
            painter.setPen(QPen(QColor("#FFFFFF"), 1))
            for (wr, wc) in self.hybrid_waypoints[1:-1]:
                painter.drawEllipse(QPointF(wc * cs + cs / 2, wr * cs + cs / 2), 4, 4)

        painter.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("人工智能路径搜索系统：A* vs A*+遗传算法混合优化")
        self.map = GridMap(25)
        self.canvas = CanvasWidget(self.map)

        btn_run = QPushButton("运行混合路径推理与对比")
        btn_run.setMinimumHeight(42)
        btn_run.clicked.connect(self.run_search)

        self.log_box = QTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(180)

        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("操作面板与实验指标："))
        right_layout.addWidget(btn_run)
        right_layout.addWidget(self.log_box)
        right_layout.addStretch(1)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.canvas)
        main_layout.addLayout(right_layout)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)
        self.resize(900, 580)

    def run_search(self):
        t0 = time.perf_counter()
        astar = AStarSolver(self.map)
        path_astar, steps = astar.search(self.map.start, self.map.goal)
        t_astar = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        ga_solver = HybridGASolver(self.map, path_astar)
        waypoints, _ = ga_solver.optimize(generations=25, pop_size=20)
        t_hybrid = (time.perf_counter() - t1) * 1000

        self.canvas.astar_path = path_astar
        self.canvas.hybrid_waypoints = waypoints
        self.canvas.update()

        astar_turns = ga_solver.turns(ga_solver.simplify_waypoints(path_astar))
        opt_len = ga_solver.path_length(waypoints)
        opt_turns = ga_solver.turns(waypoints)

        self.log_box.setText(
            f"【A* 基线】扩展节点: {steps} | 拐点数: {astar_turns} | 路径长度: {len(path_astar)-1} 步 | 耗时: {t_astar:.2f} ms\n"
            f"【A*+GA 混合优化】拐点数: {opt_turns} | 平滑后长度: {opt_len:.1f} | 优化耗时: {t_hybrid:.2f} ms\n"
            f"说明：蓝实线为A*基线路径，橙虚线为混合优化路径（保证无碰撞）。"
        )

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())

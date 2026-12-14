from collections import deque
import heapq
import itertools
import random
import time
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import streamlit as st

# Sayfa Yapılandırması
st.set_page_config(
    page_title="25 Evlik Mahalle Kargo Dağıtım Simülasyonu",
    page_icon="🚚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 26px; font-weight: 700; color: #f8fafc; margin-bottom: 2px; }
    .sub-text { font-size: 14px; color: #94a3b8; margin-bottom: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<p class="main-title">🚚 25 Evlik Mahalle Kargo Dağıtım ve Rota Optimizasyonu</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="sub-text">5 Paralel Sokak • BFS, DFS, UCS, A* ve Greedy Algoritmaları ile Teslimat Planlama</p>',
    unsafe_allow_html=True,
)


# --- 1. 25 EVLİK (5x5) MAHALLE VE ARA SOKAK BAĞLANTILARI GRAF YAPISI ---
class NeighborhoodDeliveryNetwork:

    def __init__(self, num_streets=5, houses_per_street=5):
        self.num_streets = num_streets
        self.houses_per_street = houses_per_street
        self.graph = {}
        self.pos = {}
        self.meta = {}
        self._build_network()

    def _add_edge(self, u, v, cost):
        self.graph.setdefault(u, []).append((v, cost))
        self.graph.setdefault(v, []).append((u, cost))

    def _build_network(self):
        # Her sokaktaki yatay komşuluk maliyetleri (Ev1-Ev2-Ev3-Ev4-Ev5)
        horizontal_costs = [
            [2, 3, 2, 4],  # Sokak 1
            [3, 2, 4, 2],  # Sokak 2
            [2, 4, 2, 3],  # Sokak 3
            [4, 2, 3, 2],  # Sokak 4
            [2, 3, 3, 2],  # Sokak 5
        ]

        for s in range(self.num_streets):
            y = (self.num_streets - 1 - s) * 2.8
            for h in range(self.houses_per_street):
                node = f"S{s+1}-Ev{h+1}"
                x = h * 3.8
                self.pos[node] = (x, y)
                self.meta[node] = (s, h)
                self.graph.setdefault(node, [])

                if h > 0:
                    prev_node = f"S{s+1}-Ev{h}"
                    cost = horizontal_costs[s][h - 1]
                    self._add_edge(prev_node, node, cost)

        # Bazı evlerin altındaki evle komşuluğu (dikey ara sokak bağlantıları)
        vertical_connections = [
            ("S1-Ev1", "S2-Ev1", 4),
            ("S1-Ev3", "S2-Ev3", 3),
            ("S1-Ev5", "S2-Ev5", 5),
            ("S2-Ev2", "S3-Ev2", 3),
            ("S2-Ev4", "S3-Ev4", 4),
            ("S2-Ev5", "S3-Ev5", 5),
            ("S3-Ev1", "S4-Ev1", 4),
            ("S3-Ev3", "S4-Ev3", 3),
            ("S3-Ev4", "S4-Ev4", 5),
            ("S4-Ev2", "S5-Ev2", 4),
            ("S4-Ev3", "S5-Ev3", 3),
            ("S4-Ev5", "S5-Ev5", 4),
        ]

        for u, v, cost in vertical_connections:
            self._add_edge(u, v, cost)

    def heuristic(self, u, v):
        s1, h1 = self.meta[u]
        s2, h2 = self.meta[v]
        return abs(h1 - h2) * 2.0 + abs(s1 - s2) * 3.0

    def path_cost(self, path):
        if not path or len(path) < 2:
            return 0
        total = 0
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            for nbr, w in self.graph[u]:
                if nbr == v:
                    total += w
                    break
        return total

    # --- ARAMA ALGORİTMALARI ---
    def bfs(self, start, goal):
        queue = deque([[start]])
        visited = {start}
        expanded = 0

        while queue:
            path = queue.popleft()
            node = path[-1]
            expanded += 1

            if node == goal:
                return path, self.path_cost(path), expanded

            for neighbor, _ in self.graph.get(node, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])
        return None, float("inf"), expanded

    def dfs(self, start, goal):
        stack = [[start]]
        visited = set()
        expanded = 0

        while stack:
            path = stack.pop()
            node = path[-1]

            if node not in visited:
                visited.add(node)
                expanded += 1

                if node == goal:
                    return path, self.path_cost(path), expanded

                for neighbor, _ in reversed(self.graph.get(node, [])):
                    if neighbor not in visited:
                        stack.append(path + [neighbor])
        return None, float("inf"), expanded

    def ucs(self, start, goal):
        counter = itertools.count()
        pq = [(0, next(counter), [start])]
        best_g = {start: 0}
        expanded = 0

        while pq:
            cost, _, path = heapq.heappop(pq)
            node = path[-1]

            if cost > best_g.get(node, float("inf")):
                continue
            expanded += 1

            if node == goal:
                return path, cost, expanded

            for neighbor, weight in self.graph.get(node, []):
                new_cost = cost + weight
                if new_cost < best_g.get(neighbor, float("inf")):
                    best_g[neighbor] = new_cost
                    heapq.heappush(pq, (new_cost, next(counter), path + [neighbor]))
        return None, float("inf"), expanded

    def greedy(self, start, goal):
        counter = itertools.count()
        pq = [(self.heuristic(start, goal), next(counter), [start])]
        visited = set()
        expanded = 0

        while pq:
            _, _, path = heapq.heappop(pq)
            node = path[-1]

            if node in visited:
                continue
            visited.add(node)
            expanded += 1

            if node == goal:
                return path, self.path_cost(path), expanded

            for neighbor, _ in self.graph.get(node, []):
                if neighbor not in visited:
                    h = self.heuristic(neighbor, goal)
                    heapq.heappush(pq, (h, next(counter), path + [neighbor]))
        return None, float("inf"), expanded

    def astar(self, start, goal):
        counter = itertools.count()
        pq = [(self.heuristic(start, goal), 0, next(counter), [start])]
        best_g = {start: 0}
        expanded = 0

        while pq:
            _, g_val, _, path = heapq.heappop(pq)
            node = path[-1]

            if g_val > best_g.get(node, float("inf")):
                continue
            expanded += 1

            if node == goal:
                return path, g_val, expanded

            for neighbor, weight in self.graph.get(node, []):
                new_g = g_val + weight
                if new_g < best_g.get(neighbor, float("inf")):
                    best_g[neighbor] = new_g
                    new_f = new_g + self.heuristic(neighbor, goal)
                    heapq.heappush(pq, (new_f, new_g, next(counter), path + [neighbor]))
        return None, float("inf"), expanded

    # --- ÇOK DURAKLI TESLİMAT PLANLAMA ---
    def plan_multi_delivery(self, start, targets, algo_key):
        remaining = list(dict.fromkeys(targets))
        if start in remaining:
            remaining.remove(start)

        current = start
        full_path = [start]
        delivery_order = []
        legs = []
        total_cost = 0
        total_expanded = 0

        while remaining:
            best_target = None
            best_leg_path = None
            best_leg_cost = float("inf")
            best_leg_expanded = 0
            best_score = float("inf")

            for cand in remaining:
                if algo_key == "BFS":
                    p, c, exp = self.bfs(current, cand)
                    score = len(p) - 1
                elif algo_key == "DFS":
                    p, c, exp = self.dfs(current, cand)
                    score = len(p) - 1
                elif algo_key == "UCS":
                    p, c, exp = self.ucs(current, cand)
                    score = c
                elif algo_key == "GREEDY":
                    p, c, exp = self.greedy(current, cand)
                    score = self.heuristic(current, cand)
                else:
                    p, c, exp = self.astar(current, cand)
                    score = c

                if score < best_score:
                    best_score = score
                    best_target = cand
                    best_leg_path = p
                    best_leg_cost = c
                    best_leg_expanded = exp

            full_path.extend(best_leg_path[1:])
            delivery_order.append(best_target)
            total_cost += best_leg_cost
            total_expanded += best_leg_expanded
            legs.append(
                {
                    "step": len(delivery_order),
                    "from": current,
                    "to": best_target,
                    "path": best_leg_path,
                    "cost": best_leg_cost,
                    "expanded": best_leg_expanded,
                }
            )

            remaining.remove(best_target)
            current = best_target

        return {
            "full_path": full_path,
            "delivery_order": delivery_order,
            "total_cost": total_cost,
            "total_expanded": total_expanded,
            "legs": legs,
        }


@st.cache_resource
def get_network():
    return NeighborhoodDeliveryNetwork(num_streets=5, houses_per_street=5)


net = get_network()
all_nodes = list(net.pos.keys())


# --- 2. BELİRGİN EV İKONLARI VE 25 EVLİK MAHALLE GÖRSELLEŞTİRME ---
def draw_house_icon(ax, x, y, fill_color, roof_color, border_color="#ffffff", size=0.58):
    body_w = size * 1.35
    body_h = size * 0.92

    # Ev gövdesi
    body = patches.Rectangle(
        (x - body_w / 2, y - body_h / 2),
        body_w,
        body_h,
        facecolor=fill_color,
        edgecolor=border_color,
        linewidth=1.8,
        zorder=6,
    )
    ax.add_patch(body)

    # Ev çatısı
    roof_pts = [
        (x - body_w * 0.68, y + body_h / 2),
        (x + body_w * 0.68, y + body_h / 2),
        (x, y + body_h / 2 + size * 0.62),
    ]
    roof = patches.Polygon(
        roof_pts,
        closed=True,
        facecolor=roof_color,
        edgecolor=border_color,
        linewidth=1.8,
        zorder=7,
    )
    ax.add_patch(roof)

    # Kapı
    door_w = body_w * 0.26
    door_h = body_h * 0.52
    door = patches.Rectangle(
        (x - door_w / 2, y - body_h / 2),
        door_w,
        door_h,
        facecolor="#0f172a",
        edgecolor=border_color,
        linewidth=0.8,
        zorder=8,
    )
    ax.add_patch(door)

    # Sol ve sağ pencereler
    win_size = body_w * 0.18
    for wx in [x - body_w * 0.30, x + body_w * 0.12]:
        win = patches.Rectangle(
            (wx, y + body_h * 0.05),
            win_size,
            win_size,
            facecolor="#fef08a",
            edgecolor="#0f172a",
            linewidth=0.6,
            zorder=8,
        )
        ax.add_patch(win)


def render_street_map(
    start_node,
    target_nodes,
    full_path=None,
    current_step=None,
    show_costs=False,
):
    fig, ax = plt.subplots(figsize=(11.5, 8.2), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")

    max_x = (net.houses_per_street - 1) * 3.8
    max_y = (net.num_streets - 1) * 2.8

    # Sokak etiketleri (sol tarafta)
    for s in range(net.num_streets):
        y = (net.num_streets - 1 - s) * 2.8
        ax.text(
            -1.1,
            y,
            f"Sokak {s+1}",
            color="#38bdf8",
            fontsize=10.5,
            fontweight="bold",
            va="center",
            ha="right",
        )

    # Komşuluk bağlantısı olan yatay ve dikey sokakları çiz
    drawn_edges = set()
    for u, neighbors in net.graph.items():
        for v, cost in neighbors:
            if (v, u) in drawn_edges:
                continue
            drawn_edges.add((u, v))
            x1, y1 = net.pos[u]
            x2, y2 = net.pos[v]

            ax.plot(
                [x1, x2],
                [y1, y2],
                color="#1e293b",
                linewidth=11,
                solid_capstyle="round",
                zorder=1,
            )
            ax.plot(
                [x1, x2],
                [y1, y2],
                color="#64748b",
                linewidth=1.2,
                linestyle="--",
                zorder=2,
            )

            if show_costs:
                mx, my = (x1 + x2) / 2, (y1 + y2) / 2
                ax.text(
                    mx,
                    my,
                    str(cost),
                    color="#38bdf8",
                    fontsize=8,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(
                        boxstyle="round,pad=0.2",
                        fc="#0f172a",
                        ec="#475569",
                        lw=0.9,
                    ),
                    zorder=4,
                )

    # Aktif Rota Çizimi
    active_truck_node = start_node
    delivered_so_far = set()

    if full_path and current_step is not None and current_step > 0:
        sub_path = full_path[: current_step + 1]
        active_truck_node = sub_path[-1]

        for node in sub_path:
            if node in target_nodes:
                delivered_so_far.add(node)

        for i in range(len(sub_path) - 1):
            u, v = sub_path[i], sub_path[i + 1]
            x1, y1 = net.pos[u]
            x2, y2 = net.pos[v]
            ax.plot(
                [x1, x2],
                [y1, y2],
                color="#f59e0b",
                linewidth=5.0,
                solid_capstyle="round",
                zorder=3,
            )

    # 25 Ev İkonunu Yerleştir (Yüksek kontrastlı renkler)
    for node, (x, y) in net.pos.items():
        if node == start_node:
            body_col = "#10b981"
            roof_col = "#047857"
            border_col = "#ffffff"
        elif node in delivered_so_far:
            body_col = "#0ea5e9"
            roof_col = "#0369a1"
            border_col = "#ffffff"
        elif node in target_nodes:
            body_col = "#f97316"
            roof_col = "#c2410c"
            border_col = "#fef08a"
        else:
            body_col = "#64748b"
            roof_col = "#334155"
            border_col = "#e2e8f0"

        draw_house_icon(
            ax,
            x,
            y,
            fill_color=body_col,
            roof_color=roof_col,
            border_color=border_col,
            size=0.58,
        )

        # Ev ismi etiketi
        ax.text(
            x,
            y - 0.56,
            node,
            color="#f8fafc",
            fontsize=8.2,
            fontweight="bold"
            if (node == start_node or node in target_nodes)
            else "normal",
            ha="center",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.15",
                fc="#0e1117",
                ec="none",
                alpha=0.85,
            ),
            zorder=9,
        )

        if node in target_nodes and node != start_node:
            badge = "✓" if node in delivered_so_far else "📦"
            ax.text(
                x + 0.52,
                y + 0.36,
                badge,
                fontsize=10.5,
                ha="center",
                va="center",
                zorder=10,
            )

    # Kargo Aracı (Animasyon İmleci)
    if full_path is not None:
        tx, ty = net.pos[active_truck_node]
        ax.scatter(
            [tx],
            [ty + 0.78],
            s=260,
            color="#facc15",
            edgecolors="#0f172a",
            linewidths=2.0,
            marker="o",
            zorder=11,
        )
        ax.text(
            tx,
            ty + 0.78,
            "🚚",
            fontsize=12,
            ha="center",
            va="center",
            zorder=12,
        )

    legend_items = [
        patches.Patch(color="#10b981", label="Başlangıç Noktası"),
        patches.Patch(color="#f97316", label="Kargo Verilecek Ev"),
        patches.Patch(color="#0ea5e9", label="Teslim Edildi"),
        patches.Patch(color="#64748b", label="Diğer Evler"),
    ]
    ax.legend(
        handles=legend_items,
        loc="upper right",
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#475569",
        labelcolor="white",
        fontsize=8.5,
    )

    ax.set_xlim(-2.6, max_x + 1.8)
    ax.set_ylim(-1.1, max_y + 1.6)
    ax.axis("off")
    plt.tight_layout()
    return fig


# --- 3. SOL KONTROL PANELİ ---
st.sidebar.markdown("### 🎛️ Kargo ve Rota Ayarları")

start_node = st.sidebar.selectbox(
    "🏠 Başlangıç Evini Seçin (Depo):", all_nodes, index=0
)

available_targets = [n for n in all_nodes if n != start_node]

cargo_count = st.sidebar.slider(
    "📦 Dağıtılacak Kargo Sayısı:",
    min_value=1,
    max_value=len(available_targets),
    value=5,
)

if "target_multiselect" not in st.session_state:
    st.session_state.target_multiselect = [
        "S1-Ev4",
        "S2-Ev2",
        "S3-Ev5",
        "S4-Ev1",
        "S5-Ev3",
    ]

if st.sidebar.button("🎲 Rastgele Kargo Noktaları Ata"):
    st.session_state.target_multiselect = random.sample(
        available_targets, cargo_count
    )
    st.session_state.route_result = None

synced_targets = [
    n for n in st.session_state.target_multiselect if n in available_targets
]
if len(synced_targets) > cargo_count:
    synced_targets = synced_targets[:cargo_count]
elif len(synced_targets) < cargo_count:
    extras = [n for n in available_targets if n not in synced_targets]
    synced_targets.extend(extras[: cargo_count - len(synced_targets)])
st.session_state.target_multiselect = synced_targets

selected_targets = st.sidebar.multiselect(
    f"📍 Kargo Noktalarını Seçin ({cargo_count} Adet):",
    options=available_targets,
    max_selections=cargo_count,
    key="target_multiselect",
)

algorithm_label = st.sidebar.selectbox(
    "🧠 Arama Algoritması:",
    [
        "A* (Maliyet + Sezgisel: g(n) + h(n))",
        "UCS (En Düşük Maliyet: g(n))",
        "Greedy (Açgözlü Arama: Sadece h(n))",
        "BFS (Genişlik Öncelikli - En Az Durak)",
        "DFS (Derinlik Öncelikli - Keşif Odaklı)",
    ],
)

algo_map = {
    "A* (Maliyet + Sezgisel: g(n) + h(n))": "ASTAR",
    "UCS (En Düşük Maliyet: g(n))": "UCS",
    "Greedy (Açgözlü Arama: Sadece h(n))": "GREEDY",
    "BFS (Genişlik Öncelikli - En Az Durak)": "BFS",
    "DFS (Derinlik Öncelikli - Keşif Odaklı)": "DFS",
}
selected_algo = algo_map[algorithm_label]

show_costs_on_map = st.sidebar.checkbox(
    "🔢 Yol Maliyetlerini Haritada Göster", value=False
)

anim_speed = st.sidebar.select_slider(
    "⏱️ Animasyon Hızı:",
    options=["Yavaş", "Normal", "Hızlı"],
    value="Normal",
)
speed_delay = {"Yavaş": 0.65, "Normal": 0.35, "Hızlı": 0.15}[anim_speed]

col_btn1, col_btn2 = st.sidebar.columns(2)
calc_clicked = col_btn1.button("🚀 Rota Çıkar", type="primary")
play_clicked = col_btn2.button("▶️ Animasyon")

if calc_clicked:
    if len(selected_targets) != cargo_count:
        st.sidebar.warning(
            f"Lütfen tam olarak {cargo_count} adet kargo noktası seçin."
        )
    else:
        st.session_state.route_result = net.plan_multi_delivery(
            start_node, selected_targets, selected_algo
        )
        st.session_state.play_anim = False

if play_clicked:
    if len(selected_targets) != cargo_count:
        st.sidebar.warning(
            f"Lütfen tam olarak {cargo_count} adet kargo noktası seçin."
        )
    else:
        st.session_state.route_result = net.plan_multi_delivery(
            start_node, selected_targets, selected_algo
        )
        st.session_state.play_anim = True


# --- 4. ANA EKRAN: MAHALLE HARİTASI, ANİMASYON VE YOL RAPORU ---
col_map, col_info = st.columns([2.4, 1])

route_res = st.session_state.get("route_result", None)

with col_map:
    map_placeholder = st.empty()

    if route_res:
        full_path = route_res["full_path"]
        max_step = len(full_path) - 1

        if st.session_state.get("play_anim", False):
            for step_idx in range(max_step + 1):
                fig = render_street_map(
                    start_node,
                    selected_targets,
                    full_path=full_path,
                    current_step=step_idx,
                    show_costs=show_costs_on_map,
                )
                map_placeholder.pyplot(fig)
                plt.close(fig)
                time.sleep(speed_delay)
            st.session_state.play_anim = False
        else:
            chosen_step = st.slider(
                "🎞️ Adım Adım Rota İnceleme (Aracı Hareket Ettir):",
                min_value=0,
                max_value=max_step,
                value=max_step,
            )
            fig = render_street_map(
                start_node,
                selected_targets,
                full_path=full_path,
                current_step=chosen_step,
                show_costs=show_costs_on_map,
            )
            map_placeholder.pyplot(fig)
            plt.close(fig)
    else:
        fig = render_street_map(
            start_node, selected_targets, show_costs=show_costs_on_map
        )
        map_placeholder.pyplot(fig)
        plt.close(fig)

with col_info:
    st.markdown("### 📊 Dağıtım Yol Haritası")
    if route_res:
        st.success(f"Algoritma: **{selected_algo}** ile rota hazır!")
        m1, m2 = st.columns(2)
        m1.metric("Toplam Yol Maliyeti", f"{route_res['total_cost']} Birim")
        m2.metric("Toplam Geçilen Ev", f"{len(route_res['full_path']) - 1} Adım")
        st.metric(
            "İncelenen Düğüm Sayısı (Arama Yükü)",
            f"{route_res['total_expanded']} Düğüm",
        )

        st.markdown("#### 📦 Kargo Teslimat Sırası")
        order_str = " ➔ ".join(
            [f"**{start_node}** (Başlangıç)"]
            + [f"**{n}**" for n in route_res["delivery_order"]]
        )
        st.markdown(order_str)

        with st.expander("🧭 Etap Etap Detaylı Güzergah", expanded=True):
            for leg in route_res["legs"]:
                st.markdown(
                    f"**{leg['step']}. Teslimat:** `{leg['from']}` ➔ `{leg['to']}` "
                    f"(Maliyet: **{leg['cost']}**)"
                )
                st.caption("İzlenen yol: " + " → ".join(leg["path"]))

        st.markdown("---")
        st.markdown("#### 💰 Toplam Maliyet")
        cost_breakdown = " + ".join(str(leg["cost"]) for leg in route_res["legs"])
        st.info(
            f"**Genel Toplam Maliyet:** `{route_res['total_cost']} Birim`\n\n"
            f"**Etap Maliyetleri Toplamı:** `{cost_breakdown} = {route_res['total_cost']} Birim`"
        )
    else:
        st.info(
            "Sol menüden **kargo sayısını**, **teslimat evlerini** ve **arama"
            " algoritmasını** seçip **Rota Çıkar** veya **Animasyon** butonuna"
            " basın."
        )
        st.markdown("---")
        st.markdown("#### 💰 Toplam Maliyet")
        st.caption("Rota hesaplandığında toplam maliyet ve etap dağılımı burada görünecektir.")

    with st.expander("🛣️ Mahalle Yol Maliyetleri"):
        st.markdown(
            "- **Sokak İçi Yatay Komşular:** `2 - 4` birim\n"
            "- **Alt-Üst Dikey Ara Sokak Bağlantıları:** `3 - 5` birim"
        )
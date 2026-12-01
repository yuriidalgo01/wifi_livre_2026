from pathlib import Path

import branca.colormap as cm
import folium
import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, Voronoi, cKDTree
from shapely.geometry import Point


class _UnionFind:
    """Estrutura auxiliar para rastrear componentes conexas em O(α(N))."""

    def __init__(self, elementos):
        self.pai = {el: el for el in elementos}
        self.tamanho = {el: 1 for el in elementos}

    def encontrar(self, x):
        while self.pai[x] != x:
            self.pai[x] = self.pai[self.pai[x]]
            x = self.pai[x]
        return x

    def unir(self, a, b):
        raiz_a = self.encontrar(a)
        raiz_b = self.encontrar(b)
        if raiz_a == raiz_b:
            return
        if self.tamanho[raiz_a] < self.tamanho[raiz_b]:
            raiz_a, raiz_b = raiz_b, raiz_a
        self.pai[raiz_b] = raiz_a
        self.tamanho[raiz_a] += self.tamanho[raiz_b]


def carregar_dados_wifi(path: Path, epsg_padrao: int = 4326) -> gpd.GeoDataFrame:
    """Carrega o GeoJSON do WiFi Livre, remove geometrias inválidas e garante WGS84."""
    gdf = gpd.read_file(path)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=epsg_padrao)
    else:
        gdf = gdf.to_crs(epsg=epsg_padrao)

    gdf = gdf.reset_index(drop=True)
    gdf["id"] = gdf.index
    return gdf


def deduplicar_pontos_coincidentes(
    gdf: gpd.GeoDataFrame,
    epsg_metrico: int = 31983,
    tolerancia_metros: float = 1.0,
) -> gpd.GeoDataFrame:
    """Agrupa pontos coincidentes em um único nó, preservando contagem e IDs originais."""
    gdf_m = gdf.to_crs(epsg=epsg_metrico).copy()
    gdf_m["_rx"] = np.round(gdf_m.geometry.x / tolerancia_metros) * tolerancia_metros
    gdf_m["_ry"] = np.round(gdf_m.geometry.y / tolerancia_metros) * tolerancia_metros
    gdf_m["_id_orig"] = gdf_m["id"] if "id" in gdf_m.columns else gdf_m.index

    agrupado = (
        gdf_m.groupby(["_rx", "_ry"], as_index=False)
        .agg(
            geometry=("geometry", "first"),
            qtd_pontos=("_id_orig", "count"),
            ids_originais=("_id_orig", list),
        )
    )
    gdf_dedup = (
        gpd.GeoDataFrame(agrupado, geometry="geometry", crs=gdf_m.crs)
        .drop(columns=["_rx", "_ry"])
        .to_crs(epsg=4326)
        .reset_index(drop=True)
    )
    gdf_dedup["id"] = gdf_dedup.index
    return gdf_dedup


def enriquecer_areas_ibge(
    path_ibge: Path,
    gdf_wifi: gpd.GeoDataFrame,
    coluna_demanda: str = "dom_sem_internet",
    coluna_area: str = "area_ponderacao",
    epsg_padrao: int = 4326,
) -> gpd.GeoDataFrame:
    """
    Carrega as áreas de ponderação do IBGE, conta quantos pontos de Wi-Fi
    existem em cada polígono e calcula a demanda residual sem cobertura.
    """
    gdf_ibge = gpd.read_file(path_ibge)
    gdf_ibge = gdf_ibge[gdf_ibge.geometry.notna() & ~gdf_ibge.geometry.is_empty].copy()

    if coluna_demanda not in gdf_ibge.columns:
        raise ValueError(
            f"Coluna '{coluna_demanda}' não encontrada em {path_ibge.name}. "
            f"Colunas disponíveis: {list(gdf_ibge.columns)}"
        )

    if gdf_ibge.crs is None:
        gdf_ibge = gdf_ibge.set_crs(epsg=epsg_padrao)
    else:
        gdf_ibge = gdf_ibge.to_crs(epsg=epsg_padrao)

    wifi_proj = gdf_wifi[["geometry"]].to_crs(gdf_ibge.crs)
    wifi_por_poligono = gpd.sjoin(
        wifi_proj,
        gdf_ibge[[coluna_area, "geometry"]],
        how="inner",
        predicate="within",
    )

    contagem_wifi = (
        wifi_por_poligono.groupby(coluna_area)
        .size()
        .reset_index(name="qtd_pontos_wifi")
    )

    gdf_final = gdf_ibge.merge(contagem_wifi, on=coluna_area, how="left")
    gdf_final["qtd_pontos_wifi"] = gdf_final["qtd_pontos_wifi"].fillna(0).astype(int)
    gdf_final[coluna_demanda] = (
        pd.to_numeric(gdf_final[coluna_demanda], errors="coerce").fillna(0.0)
    )

    # Pressão de demanda: mantém 100% do peso onde há 0 pontos e reduz gradualmente onde já há cobertura
    gdf_final["demanda_residual"] = gdf_final[coluna_demanda] / (
        gdf_final["qtd_pontos_wifi"] + 1
    )
    return gdf_final


def construir_grafo_espacial(
    gdf: gpd.GeoDataFrame,
    max_conexoes: int | None = 3,
    raio_metros_extra: float | None = 500.0,
    permitir_excecao_ponte: bool = True,
    epsg_metrico: int = 31983,
) -> nx.Graph:
    """
    Constrói um grafo espacial planar (sem cruzamento de arestas),
    conectado e com limite de conexões por nó.
    Espera um GeoDataFrame já deduplicado com coluna 'id'.
    """
    gdf_m = gdf.to_crs(epsg=epsg_metrico)
    coords = np.column_stack([gdf_m.geometry.x.values, gdf_m.geometry.y.values])
    ids = gdf["id"].astype(int).tolist()
    n = len(coords)

    G = nx.Graph()
    for row in gdf.itertuples(index=False):
        G.add_node(
            int(row.id),
            lat=row.geometry.y,
            lon=row.geometry.x,
            qtd_pontos=int(getattr(row, "qtd_pontos", 1)),
            ids_originais=getattr(row, "ids_originais", [int(row.id)]),
        )

    if n < 2:
        return G

    pares = set()
    if n == 2:
        pares.add((0, 1))
    else:
        tri = Delaunay(coords)
        for a, b, c in tri.simplices:
            for u, v in ((a, b), (b, c), (a, c)):
                pares.add((min(int(u), int(v)), max(int(u), int(v))))

    arestas = [
        (float(np.linalg.norm(coords[u] - coords[v])), ids[u], ids[v])
        for u, v in pares
    ]
    arestas.sort(key=lambda item: item[0])

    uf = _UnionFind(ids)

    def pode_conectar(u: int, v: int) -> bool:
        if max_conexoes is None:
            return True
        return G.degree(u) < max_conexoes and G.degree(v) < max_conexoes

    def adicionar_aresta(u: int, v: int, dist: float, tipo: str) -> None:
        G.add_edge(
            u,
            v,
            distance=dist,
            weight=1.0 / (dist + 1.0),
            tipo=tipo,
        )

    # Fase 1: conecta componentes respeitando max_conexoes
    for dist, u, v in arestas:
        if uf.encontrar(u) != uf.encontrar(v) and pode_conectar(u, v):
            adicionar_aresta(u, v, dist, tipo="ponte")
            uf.unir(u, v)

    # Fase 1b: garante 1 único grafo caso alguma ponte tenha batido no limite de grau
    if permitir_excecao_ponte:
        for dist, u, v in arestas:
            if uf.encontrar(u) != uf.encontrar(v):
                adicionar_aresta(u, v, dist, tipo="ponte_excecao")
                uf.unir(u, v)

    # Fase 2: adiciona conexões locais extras (sem cruzar arestas) dentro do raio
    if raio_metros_extra is not None and raio_metros_extra > 0:
        for dist, u, v in arestas:
            if dist > raio_metros_extra:
                break
            if not G.has_edge(u, v) and pode_conectar(u, v):
                adicionar_aresta(u, v, dist, tipo="extra")

    return G


def aplicar_clusterizacao(G: nx.Graph, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Adiciona colunas de clusterização por Componentes Conexas e Louvain."""
    gdf = gdf.copy()

    cluster_cc = {
        node: cluster_id
        for cluster_id, comp in enumerate(nx.connected_components(G))
        for node in comp
    }
    gdf["cluster_componentes"] = gdf["id"].map(cluster_cc)

    comunidades = nx.community.louvain_communities(G, weight="weight", seed=42)
    cluster_louvain = {
        node: cluster_id
        for cluster_id, com in enumerate(comunidades)
        for node in com
    }
    gdf["cluster_louvain"] = gdf["id"].map(cluster_louvain)
    return gdf


def identificar_vertices_centro(
    gdf: gpd.GeoDataFrame,
    coluna_cluster: str = "cluster_louvain",
    epsg_metrico: int = 31983,
) -> gpd.GeoDataFrame:
    """Marca o vértice mais próximo do centroide geométrico de cada cluster."""
    gdf = gdf.reset_index(drop=True).copy()
    gdf_proj = gdf.to_crs(epsg=epsg_metrico)

    coords = np.column_stack([gdf_proj.geometry.x, gdf_proj.geometry.y])
    ids_centros = []

    for _, grupo in gdf_proj.groupby(coluna_cluster):
        indices = grupo.index.to_numpy()
        pts = coords[indices]
        centroide = pts.mean(axis=0)
        distancias = np.linalg.norm(pts - centroide, axis=1)
        idx_mais_proximo = indices[np.argmin(distancias)]
        ids_centros.append(gdf.loc[idx_mais_proximo, "id"])

    gdf["is_centro"] = gdf["id"].isin(ids_centros)
    return gdf


def sugerir_novos_pontos_por_demanda(
    G: nx.Graph,
    gdf_wifi: gpd.GeoDataFrame,
    gdf_areas: gpd.GeoDataFrame,
    coluna_demanda: str = "dom_sem_internet",
    coluna_area: str = "area_ponderacao",
    top_n: int = 20,
    dist_min_wifi_existente_m: float = 250.0,
    dist_min_entre_sugestoes_m: float = 500.0,
    epsg_metrico: int = 31983,
) -> gpd.GeoDataFrame:
    """
    Combina candidatos do grafo (vértices de Voronoi, pontos médios de arestas
    e áreas sem Wi-Fi) com a demanda de domicílios/pessoas sem internet residencial.

    Score de prioridade = demanda_residual * (dist_vizinho_m / 1000),
    garantindo espaçamento mínimo entre os pontos sugeridos.
    """
    gdf_wifi_m = gdf_wifi.to_crs(epsg=epsg_metrico).reset_index(drop=True)
    gdf_areas_m = gdf_areas.to_crs(epsg=epsg_metrico).copy()

    coords = np.column_stack([gdf_wifi_m.geometry.x.values, gdf_wifi_m.geometry.y.values])
    coords_por_id = dict(zip(gdf_wifi_m["id"].astype(int), coords))
    tree = cKDTree(coords)

    registros = []

    # 1. Vértices de Voronoi (maiores vazios espaciais entre pontos existentes)
    if len(coords) >= 4:
        vor = Voronoi(coords)
        for vx, vy in vor.vertices:
            registros.append(
                {
                    "origem": "vazio_voronoi",
                    "betweenness": 0.0,
                    "geometry": Point(vx, vy),
                }
            )

    # 2. Pontos médios das arestas do grafo (gargalos de conectividade)
    betweenness = nx.edge_betweenness_centrality(G, weight="distance")
    for (u, v), bc in betweenness.items():
        meio = (coords_por_id[u] + coords_por_id[v]) / 2.0
        registros.append(
            {
                "origem": "gargalo_aresta",
                "betweenness": float(bc),
                "geometry": Point(meio[0], meio[1]),
            }
        )

    # 3. Ponto representativo das áreas de ponderação que ainda têm 0 pontos de Wi-Fi
    areas_sem_wifi = gdf_areas_m[
        (gdf_areas_m["qtd_pontos_wifi"] == 0) & (gdf_areas_m[coluna_demanda] > 0)
    ]
    for geom in areas_sem_wifi.geometry:
        registros.append(
            {
                "origem": "area_sem_wifi",
                "betweenness": 0.0,
                "geometry": geom.representative_point(),
            }
        )

    gdf_cand = gpd.GeoDataFrame(registros, geometry="geometry", crs=gdf_wifi_m.crs)

    # Spatial join: descarta candidatos fora do município e associa a demanda real do IBGE
    colunas_ibge = [
        coluna_area,
        coluna_demanda,
        "qtd_pontos_wifi",
        "demanda_residual",
        "geometry",
    ]
    gdf_cand = gpd.sjoin(
        gdf_cand,
        gdf_areas_m[colunas_ibge],
        how="inner",
        predicate="within",
    ).drop(columns=["index_right"])

    if gdf_cand.empty:
        return gpd.GeoDataFrame(columns=colunas_ibge, geometry="geometry", crs="EPSG:4326")

    # Distância exata de cada candidato ao ponto de Wi-Fi mais próximo
    cand_coords = np.column_stack(
        [gdf_cand.geometry.x.values, gdf_cand.geometry.y.values]
    )
    dists, _ = tree.query(cand_coords)
    gdf_cand["dist_vizinho_m"] = dists

    # Filtra candidatos muito próximos de pontos já existentes ou em áreas sem demanda
    gdf_cand = gdf_cand[
        (gdf_cand["dist_vizinho_m"] >= dist_min_wifi_existente_m)
        & (gdf_cand[coluna_demanda] > 0)
    ].copy()

    # Índice composto: demanda não atendida (ponderada por Wi-Fi existente) x distância em km
    gdf_cand["score_prioridade"] = gdf_cand["demanda_residual"] * (
        gdf_cand["dist_vizinho_m"] / 1000.0
    )
    gdf_cand = gdf_cand.sort_values("score_prioridade", ascending=False).reset_index(
        drop=True
    )

    # Seleção gulosa com espaçamento mínimo para não empilhar sugestões no mesmo quarteirão
    selecionados_idx = []
    selecionados_coords = []
    for idx, row in gdf_cand.iterrows():
        xy = np.array([row.geometry.x, row.geometry.y])
        if all(
            np.linalg.norm(xy - anterior) >= dist_min_entre_sugestoes_m
            for anterior in selecionados_coords
        ):
            selecionados_idx.append(idx)
            selecionados_coords.append(xy)
            if len(selecionados_idx) >= top_n:
                break

    sugestoes = (
        gdf_cand.loc[selecionados_idx]
        .to_crs(epsg=4326)
        .reset_index(drop=True)
    )
    sugestoes["rank"] = np.arange(1, len(sugestoes) + 1)
    sugestoes["lat"] = sugestoes.geometry.y
    sugestoes["lon"] = sugestoes.geometry.x
    return sugestoes


def gerar_mapa_folium(
    gdf_wifi: gpd.GeoDataFrame,
    G: nx.Graph,
    gdf_areas: gpd.GeoDataFrame,
    sugestoes: gpd.GeoDataFrame,
    coluna_cluster: str = "cluster_louvain",
    coluna_demanda: str = "dom_sem_internet",
    coluna_area: str = "area_ponderacao",
    api_key: str | None = None,
    output_html: str = "grafo_espacial_sugestoes.html",
) -> folium.Map:
    """Gera o mapa interativo com coroplético IBGE, grafo espacial e sugestões priorizadas."""
    centro_lat = gdf_wifi.geometry.y.mean()
    centro_lon = gdf_wifi.geometry.x.mean()

    if api_key:
        m = folium.Map(
            location=[centro_lat, centro_lon],
            zoom_start=11,
            tiles=f"https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png?api_key={api_key}",
            attr="&copy; OpenStreetMap contributors &copy; CARTO",
        )
    else:
        m = folium.Map(
            location=[centro_lat, centro_lon],
            zoom_start=11,
            tiles="CartoDB positron",
        )

    # Camada 1: Mapa Coroplético da demanda sem internet
    vmin = float(gdf_areas[coluna_demanda].min())
    vmax = float(gdf_areas[coluna_demanda].max())
    if vmax <= vmin:
        vmax = vmin + 1.0
    escala_cor = cm.linear.YlOrRd_09.scale(vmin, vmax)
    escala_cor.caption = f"Demanda ({coluna_demanda}) por Área de Ponderação"

    colunas_geo = [coluna_area, coluna_demanda, "qtd_pontos_wifi", "demanda_residual", "geometry"]
    gdf_areas_wgs = gdf_areas[colunas_geo].to_crs(epsg=4326)

    folium.GeoJson(
        gdf_areas_wgs,
        name="Demanda sem Internet (IBGE)",
        style_function=lambda feat: {
            "fillColor": escala_cor(feat["properties"][coluna_demanda]),
            "color": "#333333",
            "weight": 0.4,
            "fillOpacity": 0.45,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=[coluna_area, coluna_demanda, "qtd_pontos_wifi"],
            aliases=["Área de Ponderação:", "Sem Internet Residencial:", "Pontos Wi-Fi Existentes:"],
            localize=True,
        ),
    ).add_to(m)
    escala_cor.add_to(m)

    # Camada 2: Arestas do Grafo
    coords_dict = dict(zip(gdf_wifi["id"], zip(gdf_wifi.geometry.y, gdf_wifi.geometry.x)))
    grupo_arestas = folium.FeatureGroup(name="Arestas do Grafo")
    for u, v, data in G.edges(data=True):
        folium.PolyLine(
            locations=[coords_dict[u], coords_dict[v]],
            color="#555555",
            weight=1.8,
            opacity=0.6,
            tooltip=(
                f"Nós {u} ↔ {v} | Distância: {data['distance']:.1f} m "
                f"| Tipo: {data['tipo']}"
            ),
        ).add_to(grupo_arestas)
    grupo_arestas.add_to(m)

    # Camadas 3 e 4: Nós existentes e Vértices Centro
    clusters_unicos = sorted(gdf_wifi[coluna_cluster].unique())
    cmap = plt.get_cmap("tab20")
    cores = {c: mcolors.to_hex(cmap(i % 20)) for i, c in enumerate(clusters_unicos)}

    grupo_nos = folium.FeatureGroup(name="Pontos Wi-Fi (Clusters)")
    grupo_centros = folium.FeatureGroup(name="Vértices Centro", show=False)

    for row in gdf_wifi.itertuples(index=False):
        cid = getattr(row, coluna_cluster)
        eh_centro = getattr(row, "is_centro", False)
        qtd = getattr(row, "qtd_pontos", 1)

        marcador = folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=9 if eh_centro else 5,
            color="#FFFFFF" if eh_centro else "#111111",
            weight=2.5 if eh_centro else 1,
            fill=True,
            fill_color=cores[cid],
            fill_opacity=1.0 if eh_centro else 0.85,
            tooltip=(
                f"{'★ CENTRO | ' if eh_centro else ''}"
                f"ID: {row.id} | Cluster: {cid} | Grau: {G.degree(row.id)}"
                f"{f' | Pontos agrupados: {qtd}' if qtd > 1 else ''}"
            ),
        )
        marcador.add_to(grupo_centros if eh_centro else grupo_nos)

    grupo_nos.add_to(m)
    grupo_centros.add_to(m)

    # Camada 5: Sugestões priorizadas pela demanda sem internet
    grupo_sugestoes = folium.FeatureGroup(name="Sugestões Prioritárias (Demanda x Grafo)")
    cores_origem = {
        "vazio_voronoi": "#D90429",
        "gargalo_aresta": "#FB8500",
        "area_sem_wifi": "#7209B7",
    }
    for row in sugestoes.itertuples(index=False):
        cor = cores_origem.get(row.origem, "#D90429")
        demanda_val = getattr(row, coluna_demanda)
        area_val = getattr(row, coluna_area)
        folium.CircleMarker(
            location=[row.lat, row.lon],
            radius=9,
            color="#FFFFFF",
            weight=2.5,
            fill=True,
            fill_color=cor,
            fill_opacity=0.95,
            tooltip=(
                f"<b>#{row.rank} Sugestão ({row.origem})</b><br>"
                f"Área: {area_val}<br>"
                f"Sem internet: {demanda_val:,.0f}<br>"
                f"Wi-Fi existentes na área: {row.qtd_pontos_wifi}<br>"
                f"Dist. ao Wi-Fi mais próximo: {row.dist_vizinho_m:.0f} m<br>"
                f"Score prioridade: {row.score_prioridade:,.1f}"
            ),
        ).add_to(grupo_sugestoes)
    grupo_sugestoes.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(output_html)
    return m


def plotar_mapa_coropletico_estatico(
    gdf_areas: gpd.GeoDataFrame,
    sugestoes: gpd.GeoDataFrame,
    coluna_demanda: str = "dom_sem_internet",
) -> None:
    """Exibe o mapa coroplético estático (Matplotlib) com os pontos sugeridos sobrepostos."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    gdf_areas.plot(
        column=coluna_demanda,
        ax=ax,
        legend=True,
        cmap="YlOrRd",
        edgecolor="black",
        linewidth=0.1,
        legend_kwds={
            "label": f"{coluna_demanda} por Área de Ponderação",
            "orientation": "vertical",
        },
    )
    if not sugestoes.empty:
        sugestoes.to_crs(gdf_areas.crs).plot(
            ax=ax,
            color="#003049",
            edgecolor="white",
            markersize=70,
            marker="*",
            zorder=5,
            label="Sugestões de novos pontos",
        )
        ax.legend(loc="lower right")

    plt.title("Demanda sem Internet Residencial e Sugestões de Novos Pontos Wi-Fi")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# --- Execução Principal ---
if __name__ == "__main__":
    project_path = Path(r"C:\Users\x432601\Documents\GitHub\ETL_wifi_livre_2026")
    scripts_path = project_path / "Scripts_Python"

    path_ibge = scripts_path / "gdf_mapa_final.gpkg"
    path_wifi = project_path / "data" / "data_wifi_livre" / "equipamento_praca_wifi.geojson"

    # Altere para a coluna de pessoas sem internet caso seu .gpkg tenha essa métrica específica
    COLUNA_DEMANDA = "dom_sem_internet"
    COLUNA_AREA = "area_ponderacao"

    # 1. Carrega e deduplica pontos de Wi-Fi
    gdf_wifi_bruto = carregar_dados_wifi(path_wifi)
    gdf_wifi = deduplicar_pontos_coincidentes(gdf_wifi_bruto, tolerancia_metros=1.0)

    # 2. Carrega áreas do IBGE e calcula demanda residual por área de ponderação
    gdf_areas = enriquecer_areas_ibge(
        path_ibge,
        gdf_wifi,
        coluna_demanda=COLUNA_DEMANDA,
        coluna_area=COLUNA_AREA,
    )

    # 3. Constrói grafo espacial planar e clusteriza
    G = construir_grafo_espacial(
        gdf_wifi,
        max_conexoes=3,
        raio_metros_extra=500.0,
        permitir_excecao_ponte=True,
    )
    gdf_wifi = aplicar_clusterizacao(G, gdf_wifi)
    gdf_wifi = identificar_vertices_centro(gdf_wifi, coluna_cluster="cluster_louvain")

    # 4. Gera sugestões ranqueadas pelo cruzamento Grafo x Demanda sem Internet
    sugestoes = sugerir_novos_pontos_por_demanda(
        G=G,
        gdf_wifi=gdf_wifi,
        gdf_areas=gdf_areas,
        coluna_demanda=COLUNA_DEMANDA,
        coluna_area=COLUNA_AREA,
        top_n=25,
        dist_min_wifi_existente_m=250.0,
        dist_min_entre_sugestoes_m=500.0,
    )

    print(f"Pontos Wi-Fi originais: {len(gdf_wifi_bruto)} | Nós únicos: {len(gdf_wifi)}")
    print(f"Componentes conexas: {nx.number_connected_components(G)} | Arestas: {G.number_of_edges()}")
    print("\nTop sugestões de novos pontos:")
    colunas_resumo = [
        "rank",
        COLUNA_AREA,
        COLUNA_DEMANDA,
        "qtd_pontos_wifi",
        "dist_vizinho_m",
        "origem",
        "score_prioridade",
        "lat",
        "lon",
    ]
    print(sugestoes[colunas_resumo].to_string(index=False))

    # Exporta tabela de sugestões para uso posterior
    sugestoes[colunas_resumo].to_csv("sugestoes_novos_pontos_wifi.csv", index=False)

    # 5. Gera mapa interativo completo (Folium) e mapa estático (Matplotlib)
    mapa = gerar_mapa_folium(
        gdf_wifi=gdf_wifi,
        G=G,
        gdf_areas=gdf_areas,
        sugestoes=sugestoes,
        coluna_cluster="cluster_louvain",
        coluna_demanda=COLUNA_DEMANDA,
        coluna_area=COLUNA_AREA,
        output_html="grafo_espacial_sugestoes.html",
        api_key="cb1_5ilq_1_91cb21f2fea687461f44e00c",
    )
    plotar_mapa_coropletico_estatico(gdf_areas, sugestoes, coluna_demanda=COLUNA_DEMANDA)
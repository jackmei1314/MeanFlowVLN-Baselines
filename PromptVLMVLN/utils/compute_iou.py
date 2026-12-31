import numpy as np
import shapely
import shapely.geometry
from shapely.geometry import Polygon, MultiPoint
import matplotlib.pyplot as plt
from shapely.ops import nearest_points
from matplotlib.patches import Circle, Polygon as MplPolygon

def compute_inscribed_circle_iou(a, b, plot = False):
    """
    计算两个四边形的最大内接圆的交并比(IoU)
    
    参数:
        a, b: 四边形坐标列表，格式为[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    
    返回:
        最大内接圆的IoU值(0-1之间)
    """
    # 转换为numpy数组
    a = np.array(a)
    b = np.array(b)
    
    # 创建多边形对象
    poly1 = Polygon(a).convex_hull
    poly2 = Polygon(b).convex_hull
    
    # 检查多边形有效性
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0
    
    try:
        # 计算最大内接圆
        def largest_inscribed_circle(poly):
            """计算多边形的最大内接圆"""
            centroid = poly.centroid
            boundary = poly.boundary
            nearest_pt = nearest_points(centroid, boundary)[1]
            radius = centroid.distance(nearest_pt)
            if plot:
                return centroid.buffer(radius), {"center": centroid, "radius": radius}
            else:
                return centroid.buffer(radius),None
        
        circle1,plot_c1 = largest_inscribed_circle(poly1)
        circle2,plot_c2 = largest_inscribed_circle(poly2)
        
        # 计算交集和并集面积
        intersection = circle1.intersection(circle2).area
        union = circle1.union(circle2).area
        
        # 计算IoU
        iou = intersection / union if union > 0 else 0.0
        
    except (shapely.geos.TopologicalError, ValueError) as e:
        print(f'Error computing inscribed circle IoU: {e}, setting to 0')
        iou = 0.0

    if plot:
        # the original methods to calculate iou by quadrilateral.
        union_poly = np.concatenate((a, b))  # Merge two box coordinates to become 8*2
        if not poly1.intersects(poly2):  # If the two quadrilaterals do not intersect
            iou_2 = 0
        else:
            try:
                inter_area = poly1.intersection(poly2).area  # intersection area
                # union_area = poly1.area + poly2.area - inter_area
                union_area = MultiPoint(union_poly).convex_hull.area
                if union_area == 0:
                    iou_2 = 0
                # iou = float(inter_area)/(union_area-inter_area)  #wrong
                iou_2 = float(inter_area) / union_area
                # iou=float(inter_area) /(poly1.area+poly2.area-inter_area)
                # The source code gives two ways to calculate IOU, the first one is: intersection part / area of the smallest polygon containing two quadrilaterals
                # The second one: intersection/merge (common way to calculate IOU of rectangular box)
            except shapely.geos.TopologicalError:
                print('shapely.geos.TopologicalError occured, iou set to 0')
                iou_2 = 0
        
        # if iou_2 < iou and iou > 0.4 and iou_2 < 0.4:
        #     plot_result(a, b, plot_c1, plot_c2, iou, iou_2)
        if iou > 0.9 and iou_2 < 0.9:
            plot_result(a, b, plot_c1, plot_c2, iou, iou_2)
    return iou


def plot_result(a, b, circle1, circle2, iou, iou_2):
    """绘制四边形和它们的最大内接圆"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 绘制原始四边形
    patch1 = MplPolygon(a, closed=True, fill=False, 
                       edgecolor='blue', linewidth=2, label='Polygon 1')
    patch2 = MplPolygon(b, closed=True, fill=False, 
                       edgecolor='green', linewidth=2, label='Polygon 2')
    ax.add_patch(patch1)
    ax.add_patch(patch2)
    
    # 绘制最大内接圆
    if circle1 and circle1["radius"] > 0:
        circ1 = Circle((circle1["center"].x, circle1["center"].y), circle1["radius"],
                      fill=False, edgecolor='red', linewidth=2, 
                      linestyle='--', label='Inscribed Circle 1')
        ax.add_patch(circ1)
    
    if circle2 and circle2["radius"] > 0:
        circ2 = Circle((circle2["center"].x, circle2["center"].y), circle2["radius"],
                      fill=False, edgecolor='purple', linewidth=2, 
                      linestyle='--', label='Inscribed Circle 2')
        ax.add_patch(circ2)
    
    # 设置图形属性
    ax.set_aspect('equal')
    ax.autoscale_view()
    plt.title(f"Inscribed Circle IoU: {iou:.4f}. origainal IOU:{iou_2:.4f}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)
    plt.show()
// ============================================================================
// Conical nozzle parametric wedge mesh — 纯 Gmsh .geo 脚本
// 用法（二选一）：
//   1) Gmsh GUI：gmsh axisymmetric_nozzle.geo，改参数后点 Reload / Mesh->3D 直接看网格图；
//   2) 命令行生成 .msh：gmsh -3 axisymmetric_nozzle.geo -format msh2
//      默认输出与 .geo 同名的 axisymmetric_nozzle.msh（带全部 Physical 边界名）。
// 网格结构：5 个共形四边形截面块（Transfinite + Recombine）绕 x 轴旋转 2*ha 成 wedge，
//           周向 1 层六面体，内块共形、外台阶对应物理壁面 chamberEndStep 和 exitPlate。
// ============================================================================

// ---------------- 1. 可调参数区 ----------------
// 轴向区间端点 (mm)：高压腔 [-2,0]，锥段 [0,6]，外羽流 [6,12]
x0 = -2.0;   x1 = 0.0;   x2 = 6.0;   x3 = 12.0;

// 各轴向段的间隔数 N：写多少就是多少（段内平均间距 dx_avg = 段长 / N）
N_ch = 50;    // 高压腔段轴向间隔数（-2 到 0 mm）
N_co = 150;   // 锥段轴向间隔数（0 到 6 mm）
N_pl = 150;   // 外羽流段轴向间隔数（6 到 12 mm）

// 各轴向段的层厚比 Progression g（沿 +x 方向 dx_{k+1} = g * dx_k）
// g = 1 均匀；g < 1 向下游变细；g > 1 向下游变粗。相邻段建议保持 g 平滑衔接。
g_ch = 1.0;
g_co = 1.0;
g_pl = 1.0;

// 径向几何尺寸 (mm)
r_axis    = 0.0125;   // axis 内半径
r_step    = 0.50;     // 高压腔在 x1=0 处台阶内半径（= 锥段起点壁半径）
r_ch_top  = 1.35;     // chamberTop 高压腔外半径
r_lip     = 1.80;     // 锥段在 x2=6 处唇口半径
r_amb     = 4.0;      // ambientOuter 外羽流外半径

// 径向各块 (层数 N, 沿 +r 方向层厚比 q，即 dr_{k+1} = q * dr_k)
// q = 1 均匀；q < 1 越靠外越细（靠壁加密）；q > 1 越靠外越粗。
N_in  = 60;   q_in  = 0.985;  // 三段内块共用（保证 x1、x2 内界面 1:1 共形）
N_cho = 42;   q_cho = 1.0;    // 高压腔外环块：r_step -> r_ch_top
N_po  = 30;   q_po  = 1.06;   // 外羽流外环块：r_lip -> r_amb

// wedge 几何与 Gmsh 输出设置
wedge_half_angle_deg = 2.5;   // sym1 = -2.5°, sym2 = +2.5°
ha = wedge_half_angle_deg * Pi / 180;

Mesh.MshFileVersion = 2.2;    // UniLoWP 读取的 Gmsh 2.2 格式
Mesh.ElementOrder = 1;        // 线性单元（hex 8 节点、quad 4 节点）
Mesh.SaveAll = 0;             // 只写出带 Physical 标签的单元，不输出多余未分组面

// ---------------- 2. 截面角点（平面位于 -ha，单位转为 m） ----------------
lc = 1.0e-12;
// 下标约定：(x 组 0..3) -> 第 1~12 点
// 1:(x0,r_axis) 2:(x0,r_step) 3:(x0,r_ch_top)
// 4:(x1,r_axis) 5:(x1,r_step) 6:(x1,r_ch_top)
// 7:(x2,r_axis) 8:(x2,r_lip)  9:(x2,r_amb)
// 10:(x3,r_axis) 11:(x3,r_lip) 12:(x3,r_amb)
Point(1)  = {x0*1.0e-3, (r_axis*1.0e-3)*Cos(-ha),   (r_axis*1.0e-3)*Sin(-ha),   lc};
Point(2)  = {x0*1.0e-3, (r_step*1.0e-3)*Cos(-ha),   (r_step*1.0e-3)*Sin(-ha),   lc};
Point(3)  = {x0*1.0e-3, (r_ch_top*1.0e-3)*Cos(-ha), (r_ch_top*1.0e-3)*Sin(-ha), lc};
Point(4)  = {x1*1.0e-3, (r_axis*1.0e-3)*Cos(-ha),   (r_axis*1.0e-3)*Sin(-ha),   lc};
Point(5)  = {x1*1.0e-3, (r_step*1.0e-3)*Cos(-ha),   (r_step*1.0e-3)*Sin(-ha),   lc};
Point(6)  = {x1*1.0e-3, (r_ch_top*1.0e-3)*Cos(-ha), (r_ch_top*1.0e-3)*Sin(-ha), lc};
Point(7)  = {x2*1.0e-3, (r_axis*1.0e-3)*Cos(-ha),   (r_axis*1.0e-3)*Sin(-ha),   lc};
Point(8)  = {x2*1.0e-3, (r_lip*1.0e-3)*Cos(-ha),    (r_lip*1.0e-3)*Sin(-ha),    lc};
Point(9)  = {x2*1.0e-3, (r_amb*1.0e-3)*Cos(-ha),    (r_amb*1.0e-3)*Sin(-ha),    lc};
Point(10) = {x3*1.0e-3, (r_axis*1.0e-3)*Cos(-ha),   (r_axis*1.0e-3)*Sin(-ha),   lc};
Point(11) = {x3*1.0e-3, (r_lip*1.0e-3)*Cos(-ha),    (r_lip*1.0e-3)*Sin(-ha),    lc};
Point(12) = {x3*1.0e-3, (r_amb*1.0e-3)*Cos(-ha),    (r_amb*1.0e-3)*Sin(-ha),    lc};

// ---------------- 3. 截面边线 + Transfinite 设置 ----------------
// 轴向边（方向 +x，Progression 用 g）：1,2,3 在轴线上；8 腔体中分线；11 腔顶；12 锥壁；13 羽流中分；15 外羽流顶
Line(1)  = {1, 4};    Transfinite Line {1}  = N_ch + 1 Using Progression g_ch;
Line(2)  = {4, 7};    Transfinite Line {2}  = N_co + 1 Using Progression g_co;
Line(3)  = {7, 10};   Transfinite Line {3}  = N_pl + 1 Using Progression g_pl;

// 径向边（全部从下往上定义，方向为 +r，因此 Progression 直接用 q）
Line(4)  = {1, 2};    Transfinite Line {4}  = N_in + 1 Using Progression q_in;    // inlet 内段
Line(5)  = {4, 5};    Transfinite Line {5}  = N_in + 1 Using Progression q_in;    // x1 内共享界面
Line(6)  = {7, 8};    Transfinite Line {6}  = N_in + 1 Using Progression q_in;    // x2 内共享界面
Line(7)  = {10, 11};  Transfinite Line {7}  = N_in + 1 Using Progression q_in;    // x3 内段
Line(9)  = {5, 6};    Transfinite Line {9}  = N_cho + 1 Using Progression q_cho;  // chamberEndStep
Line(10) = {2, 3};    Transfinite Line {10} = N_cho + 1 Using Progression q_cho;  // inlet 外段
Line(14) = {11, 12};  Transfinite Line {14} = N_po + 1 Using Progression q_po;    // x3 外段
Line(16) = {8, 9};    Transfinite Line {16} = N_po + 1 Using Progression q_po;    // exitPlate

// 剩余轴向边（+x 方向）
Line(8)  = {2, 5};    Transfinite Line {8}  = N_ch + 1 Using Progression g_ch;    // r=r_step 内/外块分界（内部线）
Line(11) = {3, 6};    Transfinite Line {11} = N_ch + 1 Using Progression g_ch;    // chamberTop
Line(12) = {5, 8};    Transfinite Line {12} = N_co + 1 Using Progression g_co;    // coneWall
Line(13) = {8, 11};   Transfinite Line {13} = N_pl + 1 Using Progression g_pl;    // r=r_lip 内/外块分界（内部线）
Line(15) = {9, 12};   Transfinite Line {15} = N_pl + 1 Using Progression g_pl;    // ambientOuter

// ---------------- 4. 5 个四边形截面块 ----------------
// S1 高压腔内块: P00-P10-P11-P01
Curve Loop(1) = {1, 5, -8, -4};
Plane Surface(1) = {1};
Transfinite Surface {1} = {1, 4, 5, 2};
Recombine Surface {1};

// S2 高压腔外块: P01-P11-P12-P02
Curve Loop(2) = {8, 9, -11, -10};
Plane Surface(2) = {2};
Transfinite Surface {2} = {2, 5, 6, 3};
Recombine Surface {2};

// S3 锥段内块: P10-P20-P21-P11
Curve Loop(3) = {2, 6, -12, -5};
Plane Surface(3) = {3};
Transfinite Surface {3} = {4, 7, 8, 5};
Recombine Surface {3};

// S4 外羽流内块: P20-P30-P31-P21
Curve Loop(4) = {3, 7, -13, -6};
Plane Surface(4) = {4};
Transfinite Surface {4} = {7, 10, 11, 8};
Recombine Surface {4};

// S5 外羽流外块: P21-P31-P32-P22
Curve Loop(5) = {13, 14, -15, -16};
Plane Surface(5) = {5};
Transfinite Surface {5} = {8, 11, 12, 9};
Recombine Surface {5};

// ---------------- 5. 绕 x 轴旋转拉伸成 wedge ----------------
Extrude { {1,0,0}, {0,0,0}, 2*ha } {
    Surface{1,2,3,4,5};
    Layers{1};
    Recombine;
}

// ---------------- 6. 物理边界命名（与 conical 正式 input.conf 完全对应） ----------------
Physical Surface("chamberInlet", 1)    = {37, 59};
Physical Surface("chamberTop", 2)      = {55};
Physical Surface("chamberEndStep", 3)  = {51};
Physical Surface("coneWall", 4)        = {77};
Physical Surface("exitPlate", 5)       = {125};
Physical Surface("ambientOuter", 6)    = {121};
Physical Surface("ambientEnd", 7)      = {95, 117};
Physical Surface("axis", 8)            = {25, 69, 91};
Physical Surface("sym1", 10)           = {1, 2, 3, 4, 5};
Physical Surface("sym2", 11)           = {38, 60, 82, 104, 126};
Physical Volume("domain", 12)          = {1, 2, 3, 4, 5};

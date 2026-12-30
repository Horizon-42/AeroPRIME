# From WGS84 to ECEF to Local ENU: A Step-by-Step Derivation

**中文标题：从 WGS84 到 ECEF 再到局部 ENU：逐步推导**

## The question this document answers

The forward formula

$$
X = (R_N+h)\cos\varphi\cos\lambda,\qquad
Y = (R_N+h)\cos\varphi\sin\lambda,\qquad
Z = \big(R_N(1-e^2)+h\big)\sin\varphi
$$

looks as if $R_N$ were the distance from the centre $O$ to the surface point $S$. It is not. The formula is still exact, because it is built from a different line: the ellipsoid normal through $S$. That normal does not pass through $O$. It meets the $Z$-axis at a point $Q$ below the centre, and $R_N$ is the length $|SQ|$. Every formula in this document follows from this one picture.

**中文**

正向公式看起来好像把 $R_N$ 当成了中心 $O$ 到地表点 $S$ 的距离，但事实并非如此。这个公式仍然是精确的，因为它基于另一条线：过 $S$ 的椭球法线。这条法线并不经过 $O$，而是在中心下方的点 $Q$ 处与 $Z$ 轴相交，$R_N$ 正是长度 $|SQ|$。本文的所有公式都由这一幅几何图像推出。

![WGS84 geodetic frame: the normal through S, of length R_N, meets the Z-axis below O](assets/geodetic_ecef/00c-frame-wgs84-geodetic.svg)

*The dashed line of length $R_N$ runs from $S$ along the normal and ends on the $Z$-axis below $O$. That end point is $Q$. The flattening is exaggerated.*

*图中长度为 $R_N$ 的虚线从 $S$ 沿法线延伸，终点在 $O$ 下方的 $Z$ 轴上，这个终点就是 $Q$。图中扁率被夸大。*

---

## 1. Ellipsoid parameters

WGS84 models the Earth as an ellipsoid of revolution about the $Z$-axis. Two numbers define it: the semi-major axis $a$ (equatorial radius) and the flattening $f$.

$$
a = 6\,378\,137\ \text{m},\qquad f = \frac{1}{298.257223563}.
$$

All other parameters follow from these two. The semi-minor axis (polar radius) is

$$
b = a(1-f) = 6\,356\,752.314245\ \text{m}.
$$

The first eccentricity squared measures how far the meridian ellipse is from a circle:

$$
e^2 = \frac{a^2-b^2}{a^2} = 1-(1-f)^2 = f(2-f) = 0.00669437999014.
$$

The second eccentricity squared uses $b^2$ in the denominator instead:

$$
e'^2 = \frac{a^2-b^2}{b^2} = \frac{e^2}{1-e^2} = 0.00673949674228.
$$

Two identities are used again and again below:

$$
b^2 = a^2(1-e^2),\qquad \frac{b}{a} = \sqrt{1-e^2}.
$$

**中文**

WGS84 把地球建模为绕 $Z$ 轴旋转的椭球。它由两个数确定：长半轴 $a$（赤道半径）和扁率 $f$，取值如上。其他参数都由这两个数导出。短半轴（极半径）为 $b = a(1-f) = 6\,356\,752.314245$ m。第一偏心率平方 $e^2 = (a^2-b^2)/a^2 = f(2-f)$ 衡量子午椭圆偏离圆的程度。第二偏心率平方 $e'^2$ 的分母用 $b^2$ 代替 $a^2$，并满足 $e'^2 = e^2/(1-e^2)$。下文反复用到两个恒等式：$b^2 = a^2(1-e^2)$ 和 $b/a = \sqrt{1-e^2}$。

---

## 2. Geodetic versus geocentric latitude

Fix a longitude $\lambda$ and cut the ellipsoid with the meridian half-plane that contains the $Z$-axis. The cut is the meridian ellipse. In this plane we use two coordinates: $p \ge 0$, the distance from the $Z$-axis, and $z$, the height above the equatorial plane.

Take a surface point $S = (p_S, z_S)$. Two different lines through $S$ define two different angles.

- The **ellipsoid normal** at $S$ is perpendicular to the tangent of the ellipse. Its angle with the equatorial plane is the **geodetic latitude** $\varphi$. Extended downward, the normal meets the $Z$-axis at a point $Q$. On an oblate ellipsoid $Q$ lies below $O$ in the northern hemisphere (above $O$ in the southern one). Section 3 shows that $Q = (0, 0, -e^2R_N\sin\varphi)$ and $|SQ| = R_N$.
- The **radius vector** $\overrightarrow{OS}$ makes the **geocentric latitude** $\psi$ with the equatorial plane, so $\tan\psi = z_S/p_S$.

The two angles differ because the normal and the radius vector are different lines. Section 3 gives $z_S/p_S = (1-e^2)\tan\varphi$, hence

$$
\tan\psi = (1-e^2)\tan\varphi .
$$

For WGS84 the difference $\varphi-\psi$ peaks at about $0.192^\circ$ (about $693''$) near $45^\circ$. On the ground this is roughly 21 km, which is why the distinction matters. On a sphere ($e = 0$) the normal passes through the centre, $Q = O$ and $\psi = \varphi$. The two views then coincide.

GPS receivers, maps and the simulator all use the geodetic latitude $\varphi$. The height $h$ is also measured along the normal, not along $\overrightarrow{OS}$.

**中文**

固定经度 $\lambda$，用包含 $Z$ 轴的子午半平面去截椭球，截线就是子午椭圆。在这个平面内使用两个坐标：$p \ge 0$ 为到 $Z$ 轴的距离，$z$ 为到赤道面的高度。

取地表点 $S = (p_S, z_S)$。过 $S$ 的两条不同直线定义了两个不同的角。

- $S$ 处的**椭球法线**垂直于椭圆的切线，它与赤道面的夹角就是**大地纬度** $\varphi$。法线向下延长后与 $Z$ 轴交于点 $Q$。对扁椭球，北半球的 $Q$ 位于 $O$ 下方（南半球则在 $O$ 上方）。第 3 节将证明 $Q = (0,0,-e^2R_N\sin\varphi)$ 且 $|SQ| = R_N$。
- **向径** $\overrightarrow{OS}$ 与赤道面的夹角是**地心纬度** $\psi$，即 $\tan\psi = z_S/p_S$。

两个角不同，是因为法线和向径是两条不同的直线。由第 3 节的结果 $z_S/p_S = (1-e^2)\tan\varphi$ 可得 $\tan\psi = (1-e^2)\tan\varphi$。对 WGS84，$\varphi-\psi$ 在 $45^\circ$ 附近达到最大值约 $0.192^\circ$（约 $693''$），对应地面上约 21 km，因此这一区别不可忽略。在球面上（$e=0$）法线经过球心，$Q = O$ 且 $\psi = \varphi$，两种看法重合。

GPS 接收机、地图和本仿真器使用的都是大地纬度 $\varphi$。高度 $h$ 同样沿法线量取，而不是沿 $\overrightarrow{OS}$。

---

## 3. Derivation of $R_N$ and of the point $Q$

### 3.1 The normal direction of the meridian ellipse

The meridian ellipse is the level set $F(p,z) = 0$ of

$$
F(p,z) = \frac{p^2}{a^2} + \frac{z^2}{b^2} - 1 .
$$

The gradient of $F$ is perpendicular to the level set, so it points along the outward normal:

$$
\nabla F = \left(\frac{2p}{a^2},\ \frac{2z}{b^2}\right).
$$

By definition the normal makes the angle $\varphi$ with the $p$-axis, so its direction is $(\cos\varphi, \sin\varphi)$. Comparing the slopes of the two vectors gives

$$
\tan\varphi = \frac{z/b^2}{p/a^2} = \frac{a^2}{b^2}\,\frac{z}{p}
\quad\Longrightarrow\quad
z = \frac{b^2}{a^2}\,p\tan\varphi = (1-e^2)\,p\tan\varphi .
\tag{3.1}
$$

**中文**

子午椭圆是函数 $F(p,z) = p^2/a^2 + z^2/b^2 - 1$ 的零等值线。$F$ 的梯度垂直于等值线，因此指向外法线方向：$\nabla F = (2p/a^2,\ 2z/b^2)$。按定义，法线与 $p$ 轴夹角为 $\varphi$，方向为 $(\cos\varphi,\sin\varphi)$。比较两个向量的斜率得到式 (3.1)：$z = (1-e^2)\,p\tan\varphi$。

### 3.2 Parametrising the surface point by $\varphi$

Substitute (3.1) into the ellipse equation and use $b^2 = a^2(1-e^2)$:

$$
\frac{p^2}{a^2} + \frac{(1-e^2)^2p^2\tan^2\varphi}{a^2(1-e^2)} = 1
\quad\Longrightarrow\quad
\frac{p^2}{a^2}\Big(1 + (1-e^2)\tan^2\varphi\Big) = 1 .
$$

Solve for $p^2$ and multiply numerator and denominator by $\cos^2\varphi$:

$$
p^2 = \frac{a^2\cos^2\varphi}{\cos^2\varphi + (1-e^2)\sin^2\varphi}
     = \frac{a^2\cos^2\varphi}{1 - e^2\sin^2\varphi}.
$$

Taking the positive root and defining

$$
\boxed{\,R_N(\varphi) = \frac{a}{\sqrt{1-e^2\sin^2\varphi}}\,}
$$

we obtain the surface point in terms of $\varphi$ alone:

$$
p_S = R_N\cos\varphi,\qquad z_S = (1-e^2)\,p_S\tan\varphi = R_N(1-e^2)\sin\varphi .
\tag{3.2}
$$

**中文**

把 (3.1) 代入椭圆方程，并利用 $b^2 = a^2(1-e^2)$，得到 $\frac{p^2}{a^2}\big(1+(1-e^2)\tan^2\varphi\big) = 1$。分子分母同乘 $\cos^2\varphi$，得 $p^2 = a^2\cos^2\varphi/(1-e^2\sin^2\varphi)$。取正根并定义 $R_N(\varphi) = a/\sqrt{1-e^2\sin^2\varphi}$，地表点就只用 $\varphi$ 表示为式 (3.2)：$p_S = R_N\cos\varphi$，$z_S = R_N(1-e^2)\sin\varphi$。

### 3.3 Where the normal meets the $Z$-axis

Walk from $S$ into the ellipsoid along the inward normal $-(\cos\varphi,\sin\varphi)$:

$$
(p,z) = (p_S, z_S) - t\,(\cos\varphi,\ \sin\varphi),\qquad t \ge 0 .
$$

The line reaches the $Z$-axis when $p = 0$, that is at $t = p_S/\cos\varphi = R_N$. So the distance from $S$ to the axis, measured along the normal, is exactly $R_N$:

$$
|SQ| = R_N .
$$

The height of the intersection point is

$$
z_Q = z_S - R_N\sin\varphi = R_N(1-e^2)\sin\varphi - R_N\sin\varphi = -e^2R_N\sin\varphi ,
$$

so

$$
\boxed{\,Q = \big(0,\ 0,\ -e^2R_N\sin\varphi\big)\,}.
$$

For WGS84, $|OQ|$ is about 30.2 km at $\varphi = 45^\circ$ and 42.8 km at the pole. This offset is small next to $R_N \approx 6\,390$ km, but it is the whole reason why $\varphi \ne \psi$.

$R_N$ is also called the **prime-vertical radius of curvature**. The prime vertical is the normal section through $S$ in the east–west direction. Its radius of curvature equals $|SQ|$. One way to see this: the parallel through $S$ is a circle of radius $p_S = R_N\cos\varphi$. Its curvature $1/p_S$ points horizontally toward the axis. By Meusnier's theorem the normal curvature of the east–west section is that curvature times $\cos\varphi$, which is $1/R_N$ (see the figure below, where $\nu$ denotes $R_N$). This interpretation is not needed for the coordinate formulas. They only need $|SQ| = R_N$.

![Parallel circle of radius R_N cos φ and its projection onto the normal (ν = R_N in the figure)](assets/geodetic_ecef/03-prime-vertical-projection.svg)

**中文**

从 $S$ 出发沿内法线 $-(\cos\varphi,\sin\varphi)$ 走入椭球：$(p,z) = (p_S,z_S) - t(\cos\varphi,\sin\varphi)$。当 $p = 0$ 时直线到达 $Z$ 轴，此时 $t = p_S/\cos\varphi = R_N$。因此沿法线从 $S$ 到轴的距离恰好是 $R_N$，即 $|SQ| = R_N$。交点高度为 $z_Q = R_N(1-e^2)\sin\varphi - R_N\sin\varphi = -e^2R_N\sin\varphi$，所以 $Q = (0,0,-e^2R_N\sin\varphi)$。

对 WGS84，$|OQ|$ 在 $\varphi = 45^\circ$ 时约为 30.2 km，在极点约为 42.8 km。与 $R_N \approx 6\,390$ km 相比这个偏移很小，但它正是 $\varphi \ne \psi$ 的全部原因。

$R_N$ 也称为**卯酉圈曲率半径**。卯酉圈是过 $S$、沿东西方向的法截线，其曲率半径等于 $|SQ|$。一种理解方式：过 $S$ 的纬圈是半径为 $p_S = R_N\cos\varphi$ 的圆，其曲率 $1/p_S$ 水平指向地轴。由 Meusnier 定理，东西向法截线的法曲率等于该曲率乘以 $\cos\varphi$，即 $1/R_N$（见上图，图中 $\nu$ 即 $R_N$）。坐标公式并不需要这一解释，只需要 $|SQ| = R_N$。

---

## 4. Forward transformation: geodetic → ECEF

Let $P$ have geodetic coordinates $(\varphi, \lambda, h)$. Its foot of the normal on the ellipsoid is $S$, and $P = S + h\,\hat{\mathbf u}$, where $\hat{\mathbf u}$ is the outward unit normal at $S$. Build the ECEF coordinates in three steps.

**Step 1: horizontal part of $S$.** The segment $SQ$ has length $R_N$ and makes the angle $\varphi$ with the equatorial plane. Its projection onto that plane has length $R_N\cos\varphi$. Because $Q$ lies on the $Z$-axis, this projection runs from the axis to directly below $S$. It is therefore exactly the distance of $S$ from the $Z$-axis:

$$
p_S = R_N\cos\varphi .
$$

This horizontal distance points in the direction $(\cos\lambda, \sin\lambda, 0)$ in the equatorial plane. Splitting it by $\lambda$ gives

$$
X_S = R_N\cos\varphi\cos\lambda,\qquad Y_S = R_N\cos\varphi\sin\lambda .
$$

**Step 2: vertical part of $S$.** Along $SQ$ the point rises by $R_N\sin\varphi$ from $Q$ to $S$. But $Q$ itself lies $e^2R_N\sin\varphi$ below $O$. Measured from $O$, the height of $S$ is therefore

$$
Z_S = R_N\sin\varphi - e^2R_N\sin\varphi = R_N(1-e^2)\sin\varphi .
$$

This is where the factor $(1-e^2)$ comes from. It is the correction for the normal starting at $Q$ instead of at $O$.

**Step 3: add the height.** The height $h$ is measured along the same normal, so it extends $SQ$ to $PQ$ with length $R_N + h$. It adds $h\cos\varphi$ to the horizontal distance and $h\sin\varphi$ to the vertical one. In vector form,

$$
\hat{\mathbf u} = (\cos\varphi\cos\lambda,\ \cos\varphi\sin\lambda,\ \sin\varphi),
$$

and $P = S + h\hat{\mathbf u}$ gives

$$
\boxed{
\begin{aligned}
X &= (R_N+h)\cos\varphi\cos\lambda\\
Y &= (R_N+h)\cos\varphi\sin\lambda\\
Z &= \big(R_N(1-e^2)+h\big)\sin\varphi
\end{aligned}}
\tag{4.1}
$$

Note that $h$ is not multiplied by $(1-e^2)$. The correction belongs to the offset of $Q$, which depends on $S$ only, not on how far $P$ lies above $S$.

Equation (4.1) is closed form and exact. No approximation enters anywhere. The point to remember is that $R_N$ and $R_N+h$ are distances measured from $Q$, not from $O$.

**中文**

设 $P$ 的大地坐标为 $(\varphi,\lambda,h)$，它在椭球上的法线垂足为 $S$，且 $P = S + h\,\hat{\mathbf u}$，其中 $\hat{\mathbf u}$ 是 $S$ 处的外单位法向量。分三步构造 ECEF 坐标。

**第一步：$S$ 的水平分量。** 线段 $SQ$ 长为 $R_N$，与赤道面夹角为 $\varphi$，它在赤道面上的投影长为 $R_N\cos\varphi$。由于 $Q$ 在 $Z$ 轴上，这个投影从地轴一直延伸到 $S$ 的正下方，所以它恰好就是 $S$ 到 $Z$ 轴的距离 $p_S = R_N\cos\varphi$。这段水平距离在赤道面内指向 $(\cos\lambda,\sin\lambda,0)$，按 $\lambda$ 分解即得 $X_S$ 和 $Y_S$。

**第二步：$S$ 的竖直分量。** 沿 $SQ$ 从 $Q$ 到 $S$ 上升了 $R_N\sin\varphi$。但 $Q$ 本身位于 $O$ 下方 $e^2R_N\sin\varphi$ 处，所以从 $O$ 量起，$S$ 的高度为 $Z_S = R_N(1-e^2)\sin\varphi$。因子 $(1-e^2)$ 正是由此而来：它修正了法线从 $Q$ 而不是从 $O$ 出发这一事实。

**第三步：加上高度。** 高度 $h$ 沿同一条法线量取，它把 $SQ$ 延长为长度 $R_N+h$ 的 $PQ$，水平方向增加 $h\cos\varphi$，竖直方向增加 $h\sin\varphi$。写成向量形式即 $P = S + h\hat{\mathbf u}$，得到式 (4.1)。

注意 $h$ 不乘以 $(1-e^2)$。这个修正属于 $Q$ 的偏移，只取决于 $S$，与 $P$ 在 $S$ 上方多高无关。

式 (4.1) 是精确的闭式公式，其中没有任何近似。需要记住的是：$R_N$ 和 $R_N+h$ 都是从 $Q$ 量起的距离，而不是从 $O$。

---

## 5. Inverse transformation: ECEF → geodetic

### 5.1 Longitude and horizontal distance

Longitude and the distance from the $Z$-axis follow directly from (4.1):

$$
\lambda = \operatorname{atan2}(Y, X),\qquad p = \sqrt{X^2+Y^2} = (R_N+h)\cos\varphi .
$$

The two-argument $\operatorname{atan2}$ returns the correct quadrant over the full range $(-180^\circ, 180^\circ]$. At the poles $p = 0$ and $\lambda$ is undefined, so implementations treat $p = 0$ separately.

**中文**

经度和到 $Z$ 轴的距离可直接由 (4.1) 得到：$\lambda = \operatorname{atan2}(Y,X)$，$p = \sqrt{X^2+Y^2} = (R_N+h)\cos\varphi$。双参数 $\operatorname{atan2}$ 在整个 $(-180^\circ, 180^\circ]$ 范围内给出正确象限。在极点 $p = 0$，经度无定义，因此实现中需要单独处理 $p = 0$ 的情况。

### 5.2 Why there is no simple closed form for $\varphi$

Two equations remain for two unknowns $\varphi$ and $h$:

$$
p = (R_N+h)\cos\varphi,\qquad Z = \big(R_N(1-e^2)+h\big)\sin\varphi .
$$

Eliminate $h$: multiply the first equation by $\sin\varphi$, the second by $\cos\varphi$ and subtract. The terms with $h$ cancel and

$$
p\sin\varphi - Z\cos\varphi = e^2R_N\sin\varphi\cos\varphi .
\tag{5.1}
$$

The difficulty is that $R_N$ itself depends on $\varphi$ through a square root. Divide (5.1) by $\cos\varphi$ and write $t = \tan\varphi$. With $\sin\varphi/\sqrt{1-e^2\sin^2\varphi} = t/\sqrt{1+(1-e^2)t^2}$ this becomes

$$
p\,t - Z = \frac{e^2a\,t}{\sqrt{1+(1-e^2)t^2}} .
$$

Squaring removes the root and leaves

$$
(p\,t - Z)^2\big(1+(1-e^2)t^2\big) = e^4a^2t^2 ,
$$

a quartic in $t$. Quartics do have exact algebraic solutions, and exact closed-form methods for this problem exist (for example Vermeille 2002). They need cube roots, several square roots and careful branch selection, so they are unwieldy and slower than they look. Claessens (2019) summarises: an exact solution "involves the solution of a quartic equation", which "inevitably leads to a computationally inefficient algorithm". In practice one uses either a short iteration or a very accurate one-step approximation. Both are derived next from the same picture as the forward formula.

**中文**

剩下两个方程、两个未知量 $\varphi$ 和 $h$。消去 $h$：第一式乘以 $\sin\varphi$，第二式乘以 $\cos\varphi$，相减后含 $h$ 的项抵消，得到式 (5.1)。

困难在于 $R_N$ 本身通过平方根依赖于 $\varphi$。把 (5.1) 除以 $\cos\varphi$ 并令 $t = \tan\varphi$，利用 $\sin\varphi/\sqrt{1-e^2\sin^2\varphi} = t/\sqrt{1+(1-e^2)t^2}$，平方去根号后得到关于 $t$ 的四次方程。四次方程确有精确的代数解，此问题也存在精确的闭式解法（例如 Vermeille 2002）。但它们需要立方根、多个平方根以及仔细的分支选择，因此繁琐，实际计算也并不快。Claessens (2019) 总结道：精确解"涉及求解一个四次方程"，"不可避免地导致计算效率低的算法"。实际中要么用简短的迭代，要么用非常精确的一步近似。下面二者都从与正向公式相同的几何图像推出。

### 5.3 The fixed-point iteration

Add $e^2R_N\sin\varphi$ to both sides of the $Z$ equation:

$$
Z + e^2R_N\sin\varphi = (R_N+h)\sin\varphi .
$$

Together with $p = (R_N+h)\cos\varphi$, the ratio gives

$$
\tan\varphi = \frac{Z + e^2R_N\sin\varphi}{p} .
$$

**Geometric meaning.** $Z$ is the height of $P$ above $O$. Adding $e^2R_N\sin\varphi = |OQ|$ adds back the length from $O$ down to $Q$, so $Z + e^2R_N\sin\varphi$ is the height of $P$ above $Q$. The horizontal distance from the axis is $p$. The ratio is therefore the slope of the line $QP$, and $QP$ is the normal. The latitude is simply the angle of the line from $Q$ to $P$. If we knew $Q$ we would be done. We do not know it exactly because $|OQ|$ depends on $\varphi$. So we guess $\varphi$, place $Q$, measure the angle of $QP$ and repeat:

$$
\boxed{\,\varphi_{n+1} = \operatorname{atan2}\!\Big(Z + e^2R_N(\varphi_n)\sin\varphi_n,\ p\Big)\,}
\tag{5.2}
$$

Once $\varphi$ has converged, the height follows from $|QP| = R_N + h$ and $|QP| = p/\cos\varphi$:

$$
h = \frac{p}{\cos\varphi} - R_N .
\tag{5.3}
$$

**Starting value.** For a point on the ellipsoid, (3.1) gives $\tan\varphi = Z/\big((1-e^2)p\big)$ exactly. This is the natural start:

$$
\varphi_0 = \operatorname{atan2}\!\big(Z,\ (1-e^2)\,p\big).
$$

It is exact for $h = 0$ and only slightly off for aircraft heights.

**Convergence.** Write the update as $\varphi_{n+1} = g(\varphi_n)$. Differentiate $\tan g = (Z + e^2R_N\sin\varphi)/p$:

$$
\frac{g'}{\cos^2 g} = \frac{e^2}{p}\,\frac{d(R_N\sin\varphi)}{d\varphi}
= \frac{e^2}{p}\Big(R_N\cos\varphi + \sin\varphi\,\frac{dR_N}{d\varphi}\Big).
$$

Since $dR_N/d\varphi = e^2R_N\sin\varphi\cos\varphi/(1-e^2\sin^2\varphi)$ is itself of order $e^2$, the second term can be dropped to leading order. At the fixed point $g = \varphi$ and $p = (R_N+h)\cos\varphi$, so

$$
g'(\varphi) \approx e^2\cos^2\varphi\,\frac{R_N}{R_N+h} \le e^2 \approx \frac{1}{149}.
$$

The map is a contraction with factor about $e^2\cos^2\varphi$. Each step reduces the error by a factor of at least about 150, which is a little over two decimal digits. Section 7 confirms this: at $45^\circ$ the measured ratio of successive errors is $3.4\times10^{-3} \approx e^2/2$.

**中文**

在 $Z$ 方程两边同时加上 $e^2R_N\sin\varphi$，得到 $Z + e^2R_N\sin\varphi = (R_N+h)\sin\varphi$。再与 $p = (R_N+h)\cos\varphi$ 相除，得 $\tan\varphi = (Z + e^2R_N\sin\varphi)/p$。

**几何意义。** $Z$ 是 $P$ 在 $O$ 之上的高度。加上 $e^2R_N\sin\varphi = |OQ|$，就是把从 $O$ 向下到 $Q$ 的那段长度补回来，因此 $Z + e^2R_N\sin\varphi$ 是 $P$ 在 $Q$ 之上的高度，而到地轴的水平距离是 $p$。这个比值就是直线 $QP$ 的斜率，而 $QP$ 正是法线。纬度就是从 $Q$ 指向 $P$ 的直线的倾角。如果知道 $Q$，问题就解决了。但 $|OQ|$ 依赖于 $\varphi$，所以无法直接知道。于是先猜一个 $\varphi$，确定 $Q$，量出 $QP$ 的倾角，再重复，即式 (5.2)。$\varphi$ 收敛后，由 $|QP| = R_N + h = p/\cos\varphi$ 得到高度式 (5.3)。

**初值。** 对椭球面上的点，(3.1) 精确给出 $\tan\varphi = Z/\big((1-e^2)p\big)$，这是自然的初值 $\varphi_0 = \operatorname{atan2}(Z, (1-e^2)p)$。它在 $h=0$ 时精确，在飞机高度上只有很小的偏差。

**收敛性。** 把更新写成 $\varphi_{n+1} = g(\varphi_n)$，对 $\tan g = (Z + e^2R_N\sin\varphi)/p$ 求导。由于 $dR_N/d\varphi$ 本身是 $e^2$ 量级，第二项在主阶可以略去。在不动点处 $g = \varphi$ 且 $p = (R_N+h)\cos\varphi$，因此 $g'(\varphi) \approx e^2\cos^2\varphi\,R_N/(R_N+h) \le e^2 \approx 1/149$。该映射是压缩映射，压缩因子约为 $e^2\cos^2\varphi$。每一步误差至少缩小约 150 倍，即两位多有效数字。第 7 节验证了这一点：在 $45^\circ$ 处，相邻两步误差之比实测为 $3.4\times10^{-3} \approx e^2/2$。

### 5.4 Bowring's one-step formula (1976)

Bowring replaced the pivot $Q$ by a better one and the guess for $\varphi$ by a better parameter. The result is so accurate that a single evaluation suffices.

**The reduced latitude.** Parametrise the meridian ellipse by the reduced (parametric) latitude $\vartheta$:

$$
p = a\cos\vartheta,\qquad z = b\sin\vartheta .
$$

This satisfies $p^2/a^2 + z^2/b^2 = 1$ for every $\vartheta$. Comparing $z/p = (b/a)\tan\vartheta$ with (3.1), $z/p = (b^2/a^2)\tan\varphi$, gives

$$
\tan\vartheta = \frac{b}{a}\tan\varphi .
$$

For a point on the ellipsoid, $\tan\vartheta = aZ/(bp)$ holds exactly. For a point $P$ at height $h$ we use the same expression as an estimate of the reduced latitude of its foot $S$:

$$
\vartheta = \operatorname{atan2}(aZ,\ bp).
\tag{5.4}
$$

**The better pivot: the centre of curvature.** The normal through $S$ passes through $Q$, but it also passes through every other point on it. One special point is the centre of curvature $C$ of the meridian at $S$. It lies on the normal at distance $M$ (the meridian radius of curvature) from $S$. For the ellipse $(a\cos\vartheta, b\sin\vartheta)$ the centres of curvature form the evolute

$$
C(\vartheta) = \left(\frac{a^2-b^2}{a}\cos^3\vartheta,\ -\frac{a^2-b^2}{b}\sin^3\vartheta\right)
= \big(e^2a\cos^3\vartheta,\ -e'^2b\sin^3\vartheta\big).
$$

You can check with pen and paper that $C$ lies on the normal through $S$. The vector from $C$ to $S$ is

$$
S - C = \Big(a\cos\vartheta\,(1-e^2\cos^2\vartheta),\ \ b\sin\vartheta\,(1+e'^2\sin^2\vartheta)\Big).
$$

Using $1 + e'^2\sin^2\vartheta = (1-e^2\cos^2\vartheta)/(1-e^2)$, the common factor $(1-e^2\cos^2\vartheta)$ cancels from the slope:

$$
\frac{b\sin\vartheta}{a\cos\vartheta\,(1-e^2)} = \frac{b}{a}\cdot\frac{a^2}{b^2}\tan\vartheta = \frac{a}{b}\tan\vartheta = \tan\varphi .
$$

So $S - C$ is parallel to $(\cos\varphi, \sin\varphi)$, the normal direction. Since $P$ also lies on that normal, the latitude is the angle of the line from $C$ to $P$:

$$
\tan\varphi = \frac{Z - C_z}{p - C_p}
\quad\Longrightarrow\quad
\boxed{\,\varphi = \operatorname{atan2}\!\Big(Z + e'^2b\sin^3\vartheta,\ \ p - e^2a\cos^3\vartheta\Big)\,}
\tag{5.5}
$$

This is Bowring's formula (Claessens 2019, Eqs. 34–35, with $W = p$ and $u = \vartheta$). It has the same structure as (5.2). Instead of a pivot $Q$ on the $Z$-axis, it pivots about $C$, which is offset both horizontally and vertically.

**Why one step is enough.** Equation (5.5) is exact if $\vartheta$ is the exact reduced latitude of $S$. In practice (5.4) gives a slightly wrong value $\vartheta + \delta$ when $h \ne 0$, so the pivot moves from $C(\vartheta)$ to $C(\vartheta+\delta)$. Here the choice of pivot pays off. A basic property of the evolute is that its tangent at $C$ is the normal line of the ellipse at $S$. To first order in $\delta$, the pivot therefore slides *along the true normal*:

$$
C(\vartheta+\delta) = C(\vartheta) + \delta\,C'(\vartheta) + O(\delta^2),\qquad C'(\vartheta)\ \parallel\ \text{normal through } S .
$$

The shifted pivot leaves the true normal only by $O(\delta^2)$. Its distance to $P$ is about $M + h$, so the latitude error is $O(\delta^2)$ as well. The error in $\vartheta$ is itself small, of order $e^2h/a$, because (5.4) is exact at $h = 0$. A pivot at $Q$ would not have this property: moving $Q$ along the $Z$-axis moves it off the normal at first order. This is why the single step (5.5) beats one step of (5.2). Claessens (2019, Table 1) reports a maximum error of $2.0\times10^{-6}$ m in the latitudinal direction for all latitudes and heights from −11 km to +15 km. Section 7 reproduces this order of magnitude.

Bowring presented the formula as the start of an iteration (one could recompute $\vartheta$ from the new $\varphi$ and repeat). Near the Earth one step already reaches micrometre level, so it is usually used once (Claessens 2019, lines 50–52).

**中文**

Bowring 用一个更好的支点代替 $Q$，用一个更好的参数代替对 $\varphi$ 的猜测。结果精确到只需计算一次。

**归化纬度。** 用归化（参数）纬度 $\vartheta$ 参数化子午椭圆：$p = a\cos\vartheta$，$z = b\sin\vartheta$，它对任意 $\vartheta$ 都满足椭圆方程。将 $z/p = (b/a)\tan\vartheta$ 与 (3.1) 比较，得 $\tan\vartheta = (b/a)\tan\varphi$。对椭球面上的点，$\tan\vartheta = aZ/(bp)$ 精确成立。对高度为 $h$ 的点 $P$，用同一表达式 (5.4) 作为其垂足 $S$ 的归化纬度的估计。

**更好的支点：曲率中心。** 过 $S$ 的法线经过 $Q$，也经过法线上的任何其他点。其中一个特殊点是子午线在 $S$ 处的曲率中心 $C$，它位于法线上，距 $S$ 为子午圈曲率半径 $M$。椭圆的曲率中心构成渐屈线 $C(\vartheta) = (e^2a\cos^3\vartheta,\ -e'^2b\sin^3\vartheta)$。可以手算验证 $C$ 在过 $S$ 的法线上：利用 $1+e'^2\sin^2\vartheta = (1-e^2\cos^2\vartheta)/(1-e^2)$，$S-C$ 的斜率中公因子约去后恰为 $\tan\varphi$。由于 $P$ 也在这条法线上，纬度就是从 $C$ 指向 $P$ 的直线的倾角，即 Bowring 公式 (5.5)（Claessens 2019 式 34–35，其中 $W = p$，$u = \vartheta$）。它与 (5.2) 结构相同，只是支点不在 $Z$ 轴上的 $Q$，而在水平和竖直方向都有偏移的 $C$。

**为什么一步就够。** 若 $\vartheta$ 是 $S$ 的精确归化纬度，(5.5) 就是精确的。实际上当 $h \ne 0$ 时 (5.4) 给出略有偏差的 $\vartheta + \delta$，支点从 $C(\vartheta)$ 移到 $C(\vartheta+\delta)$。此时支点的选择显出优势：渐屈线的一个基本性质是，它在 $C$ 处的切线就是椭圆在 $S$ 处的法线。因此在 $\delta$ 的一阶近似下，支点*沿着真实法线*滑动，偏离真实法线只有 $O(\delta^2)$。它到 $P$ 的距离约为 $M+h$，所以纬度误差也是 $O(\delta^2)$。而 $\vartheta$ 的误差本身就很小，量级为 $e^2h/a$，因为 (5.4) 在 $h=0$ 时精确。若支点取 $Q$ 则没有这一性质：$Q$ 沿 $Z$ 轴移动时会在一阶上偏离法线。这就是一步 (5.5) 胜过一步 (5.2) 的原因。Claessens (2019, 表 1) 报告：在全部纬度、高度 −11 km 至 +15 km 范围内，纬度方向最大误差为 $2.0\times10^{-6}$ m。第 7 节复现了这一量级。

Bowring 把该公式作为迭代的起点提出（可以由新的 $\varphi$ 重新计算 $\vartheta$ 并重复）。在地球附近一步即可达到微米级，因此通常只用一次（Claessens 2019，第 50–52 行）。

### 5.5 A height formula that avoids $1/\cos\varphi$ (Bowring 1985)

Equation (5.3) divides by $\cos\varphi$, which tends to zero at the poles. There a tiny error in $\varphi$ is amplified into a large error in $h$. A better form projects $P - Q$ onto the normal $\hat{\mathbf u}$. In the meridian plane $P - Q = (p,\ Z + e^2R_N\sin\varphi)$ and $|P - Q| = R_N + h$, so

$$
R_N + h = p\cos\varphi + (Z + e^2R_N\sin\varphi)\sin\varphi .
$$

Solving for $h$ and using $R_N(1-e^2\sin^2\varphi) = R_N\cdot a^2/R_N^2 = a^2/R_N$:

$$
\boxed{\,h = p\cos\varphi + Z\sin\varphi - \frac{a^2}{R_N}\,}
\tag{5.6}
$$

This is Claessens (2019) Eq. 36, attributed to Bowring (1985). It is valid at every latitude, including the poles. Because it is a projection, a small error $\varepsilon$ in $\varphi$ changes $h$ only by $O(\varepsilon^2)$, while in (5.3) the error grows like $\varepsilon\,(R_N+h)\tan\varphi$. Section 7 shows the difference numerically.

**中文**

式 (5.3) 要除以 $\cos\varphi$，而它在极点趋于零，此时 $\varphi$ 的微小误差会被放大为 $h$ 的大误差。更好的形式是把 $P - Q$ 投影到法线 $\hat{\mathbf u}$ 上。在子午面内 $P-Q = (p,\ Z + e^2R_N\sin\varphi)$，且 $|P-Q| = R_N+h$，所以 $R_N + h = p\cos\varphi + (Z + e^2R_N\sin\varphi)\sin\varphi$。解出 $h$ 并利用 $R_N(1-e^2\sin^2\varphi) = a^2/R_N$，得式 (5.6)。这就是 Claessens (2019) 的式 36，出自 Bowring (1985)。它在包括极点在内的所有纬度上都成立。由于它是投影，$\varphi$ 的小误差 $\varepsilon$ 只使 $h$ 改变 $O(\varepsilon^2)$，而在 (5.3) 中误差按 $\varepsilon\,(R_N+h)\tan\varphi$ 增长。第 7 节给出数值对比。

---

## 6. The local ENU frame

### 6.1 Unit vectors at the origin $O_L$

Choose a local origin $O_L$ with geodetic coordinates $(\varphi_0, \lambda_0)$ and some height $h_0$. Let $\mathbf r_0$ be its ECEF position from (4.1). The three axes of the local East–North–Up frame are derived as follows.

**Up.** $\hat{\mathbf u}_0$ is the outward ellipsoid normal at $O_L$. In the meridian plane it is $(\cos\varphi_0, \sin\varphi_0)$. Rotating the horizontal component into the direction $(\cos\lambda_0, \sin\lambda_0, 0)$ gives

$$
\hat{\mathbf u}_0 = (\cos\varphi_0\cos\lambda_0,\ \cos\varphi_0\sin\lambda_0,\ \sin\varphi_0).
$$

This is the same $\hat{\mathbf u}$ used in Section 4. "Up" in ENU is therefore the geodetic vertical, not the direction away from $O$.

**East.** East is the direction of increasing $\lambda$ at fixed $\varphi$ and $h$. Differentiate the position (4.1) with respect to $\lambda$:

$$
\frac{\partial\mathbf r}{\partial\lambda} = (R_N+h)\cos\varphi_0\,(-\sin\lambda_0,\ \cos\lambda_0,\ 0).
$$

Normalising gives

$$
\hat{\mathbf e}_0 = (-\sin\lambda_0,\ \cos\lambda_0,\ 0).
$$

It is horizontal (no $Z$ component) and tangent to the parallel. It is perpendicular to $\hat{\mathbf u}_0$, as the dot product $-\cos\varphi_0\cos\lambda_0\sin\lambda_0 + \cos\varphi_0\sin\lambda_0\cos\lambda_0 = 0$ confirms.

**North.** North completes a right-handed frame, $\hat{\mathbf n}_0 = \hat{\mathbf u}_0 \times \hat{\mathbf e}_0$. Component by component:

$$
\hat{\mathbf u}_0\times\hat{\mathbf e}_0 =
\begin{pmatrix}
\cos\varphi_0\sin\lambda_0\cdot 0 - \sin\varphi_0\cos\lambda_0\\
\sin\varphi_0\,(-\sin\lambda_0) - \cos\varphi_0\cos\lambda_0\cdot 0\\
\cos\varphi_0\cos^2\lambda_0 + \cos\varphi_0\sin^2\lambda_0
\end{pmatrix}
=
\begin{pmatrix}
-\sin\varphi_0\cos\lambda_0\\
-\sin\varphi_0\sin\lambda_0\\
\cos\varphi_0
\end{pmatrix}
= \hat{\mathbf n}_0 .
$$

As a check, $\hat{\mathbf n}_0 = \partial\hat{\mathbf u}/\partial\varphi$ at $(\varphi_0,\lambda_0)$. It is the meridian tangent, pointing toward the north pole. The order $\hat{\mathbf u}_0\times\hat{\mathbf e}_0$ is what makes $(\hat{\mathbf e}_0, \hat{\mathbf n}_0, \hat{\mathbf u}_0)$ right-handed, with $\hat{\mathbf e}_0\times\hat{\mathbf n}_0 = \hat{\mathbf u}_0$.

![ENU basis at O_L: east tangent to the parallel, up along the ellipsoid normal, north from û₀ × ê₀](assets/geodetic_ecef/07-enu-basis-derivation.svg)

**中文**

选取局部原点 $O_L$，其大地坐标为 $(\varphi_0,\lambda_0)$，高度为 $h_0$，记其 ECEF 位置（由 (4.1) 得到）为 $\mathbf r_0$。局部东–北–天坐标系的三个轴推导如下。

**天向。** $\hat{\mathbf u}_0$ 是 $O_L$ 处的椭球外法线。它在子午面内为 $(\cos\varphi_0,\sin\varphi_0)$，把水平分量转到 $(\cos\lambda_0,\sin\lambda_0,0)$ 方向即得上式。它与第 4 节的 $\hat{\mathbf u}$ 相同，所以 ENU 的"天"是大地垂线方向，而不是背离 $O$ 的方向。

**东向。** 东是固定 $\varphi$ 和 $h$ 时 $\lambda$ 增大的方向。对位置 (4.1) 关于 $\lambda$ 求导再归一化，得 $\hat{\mathbf e}_0 = (-\sin\lambda_0,\cos\lambda_0,0)$。它是水平的（没有 $Z$ 分量），与纬圈相切，并且与 $\hat{\mathbf u}_0$ 的点积为零。

**北向。** 北向使坐标系成为右手系，$\hat{\mathbf n}_0 = \hat{\mathbf u}_0\times\hat{\mathbf e}_0$，逐分量计算见上式。作为检验，$\hat{\mathbf n}_0 = \partial\hat{\mathbf u}/\partial\varphi$，即子午线切向，指向北极。叉乘顺序 $\hat{\mathbf u}_0\times\hat{\mathbf e}_0$ 保证 $(\hat{\mathbf e}_0,\hat{\mathbf n}_0,\hat{\mathbf u}_0)$ 为右手系，且 $\hat{\mathbf e}_0\times\hat{\mathbf n}_0 = \hat{\mathbf u}_0$。

### 6.2 ENU ↔ ECEF

Put the three unit vectors into the columns of a matrix:

$$
\mathbf R = \big[\,\hat{\mathbf e}_0\ \ \hat{\mathbf n}_0\ \ \hat{\mathbf u}_0\,\big]
=
\begin{pmatrix}
-\sin\lambda_0 & -\sin\varphi_0\cos\lambda_0 & \cos\varphi_0\cos\lambda_0\\
\cos\lambda_0 & -\sin\varphi_0\sin\lambda_0 & \cos\varphi_0\sin\lambda_0\\
0 & \cos\varphi_0 & \sin\varphi_0
\end{pmatrix}.
$$

A point with local coordinates $(E, N, U)$ sits at $E$ metres along $\hat{\mathbf e}_0$, $N$ along $\hat{\mathbf n}_0$ and $U$ along $\hat{\mathbf u}_0$ from $O_L$. Its ECEF position is

$$
\mathbf r = \mathbf r_0 + E\,\hat{\mathbf e}_0 + N\,\hat{\mathbf n}_0 + U\,\hat{\mathbf u}_0
= \mathbf r_0 + \mathbf R\,[E\ \ N\ \ U]^{\mathsf T}.
$$

The columns of $\mathbf R$ are orthonormal, so $\mathbf R^{\mathsf T}\mathbf R = \mathbf I$ and $\mathbf R^{-1} = \mathbf R^{\mathsf T}$. The inverse needs no matrix inversion:

$$
[E\ \ N\ \ U]^{\mathsf T} = \mathbf R^{\mathsf T}(\mathbf r - \mathbf r_0),
$$

that is, $E = \hat{\mathbf e}_0\cdot(\mathbf r-\mathbf r_0)$, $N = \hat{\mathbf n}_0\cdot(\mathbf r-\mathbf r_0)$ and $U = \hat{\mathbf u}_0\cdot(\mathbf r-\mathbf r_0)$. Geodetic → ENU is then (4.1) followed by this projection. ENU → geodetic is the matrix product followed by the inverse of Section 5.

**中文**

把三个单位向量按列组成矩阵 $\mathbf R = [\hat{\mathbf e}_0\ \hat{\mathbf n}_0\ \hat{\mathbf u}_0]$。局部坐标为 $(E,N,U)$ 的点，从 $O_L$ 出发沿 $\hat{\mathbf e}_0$ 走 $E$ 米、沿 $\hat{\mathbf n}_0$ 走 $N$ 米、沿 $\hat{\mathbf u}_0$ 走 $U$ 米，其 ECEF 位置为 $\mathbf r = \mathbf r_0 + \mathbf R[E\ N\ U]^{\mathsf T}$。$\mathbf R$ 的列向量标准正交，所以 $\mathbf R^{-1} = \mathbf R^{\mathsf T}$，逆变换无需求逆矩阵：$[E\ N\ U]^{\mathsf T} = \mathbf R^{\mathsf T}(\mathbf r-\mathbf r_0)$，即分别与三个单位向量做点积。大地坐标 → ENU 就是先用 (4.1)，再做此投影。ENU → 大地坐标则是先做矩阵乘法，再用第 5 节的逆变换。

### 6.3 The curvature error of a fixed flat frame

The ENU frame is a tangent plane. The Earth curves away beneath it. A point on the surface at ground distance $d$ from $O_L$ lies below the plane by

$$
R - \sqrt{R^2 - d^2} \approx \frac{d^2}{2R},
$$

where $R$ is the local radius of curvature in the direction of travel. With $R \approx 6\,371$ km this is about 8 m at $d = 10$ km and about 200 m at $d = 50$ km. The error grows quadratically. If an aircraft at constant geodetic height is integrated in one fixed ENU frame, its $U$ coordinate must drop by these amounts. A flat-Earth model with constant $U$ would instead let it climb away from the surface. The directions of "up" and "north" also rotate as the aircraft moves, by an angle of about $d/R$.

For this reason the simulator does not keep one frame. `make_geo_step_from_enu_integrator` in `simulation/aerodynamic_model/casadi_simulator.py` re-anchors the ENU origin below the aircraft at every integration step. The state holds the geodetic position $(\varphi, \lambda, h)$ together with speed, heading, flight-path angle and mass. At each step:

1. It sets the ENU origin to $(\varphi, \lambda, 0)$, the point on the ellipsoid directly below the aircraft, so the aircraft starts at $(E, N, U) = (0, 0, h)$.
2. It advances the flat ENU dynamics by one RK4 step.
3. It converts the new ENU position back to geodetic coordinates (Sections 6.2 and 5) and re-projects the velocity into the ENU frame at the new position (`enu_state_to_geodetic_expr`).

Within one step the aircraft moves only $V\,\Delta t$, so the flat-frame error is of order $(V\Delta t)^2/(2R)$. For $V\Delta t = 250$ m this is about 5 mm, and it is not carried over into the next step.

**中文**

ENU 坐标系是一个切平面，而地球在其下方弯曲离开。距 $O_L$ 地面距离为 $d$ 的地表点位于切平面下方约 $d^2/(2R)$，其中 $R$ 为沿运动方向的局部曲率半径。取 $R \approx 6\,371$ km，$d = 10$ km 时约 8 m，$d = 50$ km 时约 200 m，误差按平方增长。若在一个固定 ENU 坐标系中积分一架保持大地高度不变的飞机，它的 $U$ 坐标必须下降这么多。而 $U$ 保持不变的平地模型则会让飞机逐渐远离地面。"天"和"北"的方向也会随飞机移动而旋转约 $d/R$ 的角度。

因此仿真器不使用单一坐标系。`simulation/aerodynamic_model/casadi_simulator.py` 中的 `make_geo_step_from_enu_integrator` 在每个积分步都把 ENU 原点重新锚定在飞机正下方。状态包含大地位置 $(\varphi,\lambda,h)$ 以及速度、航向角、航迹角和质量。每一步：

1. 把 ENU 原点设为 $(\varphi,\lambda,0)$，即飞机正下方的椭球面点，于是飞机从 $(E,N,U) = (0,0,h)$ 出发；
2. 用一步 RK4 推进平面 ENU 动力学；
3. 把新的 ENU 位置转换回大地坐标（第 6.2 节和第 5 节），并把速度重新投影到新位置处的 ENU 坐标系中（`enu_state_to_geodetic_expr`）。

一步之内飞机只移动 $V\Delta t$，所以平面坐标系的误差量级为 $(V\Delta t)^2/(2R)$。当 $V\Delta t = 250$ m 时约为 5 mm，而且这一误差不会带入下一步。

---

## 7. Numerical check

The snippet below implements (4.1), Bowring's inverse (5.4)–(5.5) with both height formulas (5.3) and (5.6), and the fixed-point iteration (5.2). It also runs the repository's `CoordinateConverter` on the same grid. The grid covers latitudes $-89^\circ$ to $89^\circ$ in steps of $0.25^\circ$, heights 0 to 12 km in steps of 250 m and four longitudes.

```python
import math, sys
import numpy as np
sys.path.insert(0, "/path/to/thesis/aerodynamic_model")   # adjust to your checkout
from coordinates_convertor import CoordinateConverter as C, GeodeticCoordinate as G

a = 6378137.0; f = 1/298.257223563
b = a*(1-f); e2 = f*(2-f); ep2 = e2/(1-e2)
RN = lambda phi: a/math.sqrt(1 - e2*math.sin(phi)**2)

def fwd(phi, lam, h):                                    # Eq. (4.1)
    N = RN(phi)
    return ((N+h)*math.cos(phi)*math.cos(lam),
            (N+h)*math.cos(phi)*math.sin(lam),
            (N*(1-e2)+h)*math.sin(phi))

def bowring(X, Y, Z):                                    # Eqs. (5.4)-(5.6)
    p = math.hypot(X, Y); lam = math.atan2(Y, X)
    th = math.atan2(a*Z, b*p)
    phi = math.atan2(Z + ep2*b*math.sin(th)**3, p - e2*a*math.cos(th)**3)
    N = RN(phi)
    return phi, lam, p/math.cos(phi) - N, p*math.cos(phi) + Z*math.sin(phi) - a*a/N

def fixed_point(X, Y, Z, tol=1e-12):                     # Eq. (5.2)
    p = math.hypot(X, Y); phi = math.atan2(Z, p*(1-e2))
    for n in range(1, 101):
        new = math.atan2(Z + e2*RN(phi)*math.sin(phi), p)
        if abs(new - phi) < tol: return new, n
        phi = new

worst = dict(pos=0, dlat_m=0, dh_53=0, dh_56=0, code_pos=0, code_dh=0); iters = []
for latd in np.arange(-89.0, 89.0001, 0.25):
    for h in np.arange(0.0, 12000.1, 250.0):
        for lond in (0.0, 37.0, 123.0, -71.0):
            phi0, lam0 = math.radians(latd), math.radians(lond)
            X, Y, Z = fwd(phi0, lam0, h)
            phi, lam, h1, h2 = bowring(X, Y, Z)
            worst['pos'] = max(worst['pos'], math.dist((X, Y, Z), fwd(phi, lam, h1)))
            worst['dlat_m'] = max(worst['dlat_m'], abs(phi - phi0)*a)
            worst['dh_53'] = max(worst['dh_53'], abs(h1 - h))
            worst['dh_56'] = max(worst['dh_56'], abs(h2 - h))
            ec = C.geodetic_to_ecef(G(latd, lond, h)); gc = C.ecef_to_geodetic(ec)
            ec2 = C.geodetic_to_ecef(gc)
            worst['code_pos'] = max(worst['code_pos'],
                                    math.dist((ec.x, ec.y, ec.z), (ec2.x, ec2.y, ec2.z)))
            worst['code_dh'] = max(worst['code_dh'], abs(gc.altitude - h))
            iters.append(fixed_point(X, Y, Z)[1])
for k, v in worst.items(): print(f"max {k}: {v:.3e} m")
print("fixed-point iterations: min", min(iters), "max", max(iters), "mean", np.mean(iters))
```

**Measured results** (Python 3, IEEE double precision):

| Quantity | Maximum over the grid |
|---|---|
| Round-trip ECEF position error, forward → Bowring → forward | $1.91\times10^{-6}$ m |
| Latitude error of Bowring's $\varphi$, expressed as $a\,\lvert\Delta\varphi\rvert$ | $1.28\times10^{-6}$ m |
| Height error with $h = p/\cos\varphi - R_N$ (5.3) | $1.52\times10^{-6}$ m |
| Height error with $h = p\cos\varphi + Z\sin\varphi - a^2/R_N$ (5.6) | $3.7\times10^{-9}$ m |
| Repository `CoordinateConverter`: round-trip position error | $1.91\times10^{-6}$ m |
| Repository `CoordinateConverter`: height error | $1.52\times10^{-6}$ m |

The repository code gives identical numbers to the independent implementation. Its height error of 1.5 µm matches the reference value quoted for the code. The latitude error agrees in order of magnitude with Claessens (2019, Table 1), who reports $2.0\times10^{-6}$ m over a wider height range.

**Fixed-point iteration** (5.2), started at $\varphi_0 = \operatorname{atan2}(Z, (1-e^2)p)$ and stopped when $|\varphi_{n+1}-\varphi_n| < 10^{-12}$ rad: between 1 and 4 iterations, mean 3.7. The maximum of 4 occurred for example at $73.5^\circ$ and 12 km. At $\varphi = 45^\circ$, $h = 10$ km the errors of successive iterates were

$$
5.27\times10^{-6},\ \ 1.77\times10^{-8},\ \ 5.92\times10^{-11},\ \ 1.98\times10^{-13},\ \ 5.6\times10^{-16}\ \text{rad},
$$

a constant ratio of $3.4\times10^{-3}$. This matches the predicted contraction factor $e^2\cos^2 45^\circ = 3.35\times10^{-3}$.

**Sensitivity of the two height formulas.** Perturbing the exact latitude by $10^{-9}$ rad at $h = 10$ km changes $h$ from (5.3) by 6.4 mm at $45^\circ$, 0.37 m at $89^\circ$ and 36.7 m at $89.99^\circ$. Formula (5.6) shows no change at double precision at any of these latitudes. With Bowring's exact-to-micrometre latitude this sensitivity stays invisible in the round trip above: at $89.9^\circ$, $89.999^\circ$ and $89.99999^\circ$ both formulas returned $h$ to within $10^{-9}$ m.

**Point $Q$.** At $\varphi = 53.8^\circ$, walking from $S$ along the inward normal until $p = 0$ gives $z_Q = -34\,530.674$ m. The formula $-e^2R_N\sin\varphi$ gives the same value to $10^{-10}$ m.

**Curvature of a fixed ENU frame.** Using the repository's `geodetic_to_enu` with origin $(45^\circ, 10^\circ, 0)$, a surface point 10 km north has $U = -7.85$ m and a point 50 km north has $U = -196.3$ m. The estimate $d^2/(2M)$, with the meridian radius $M$ at $45^\circ$, gives 7.85 m and 196.3 m.

**中文**

上面的代码实现了 (4.1)、使用两种高度公式 (5.3) 和 (5.6) 的 Bowring 逆变换 (5.4)–(5.5)，以及不动点迭代 (5.2)，并在同一网格上运行了仓库中的 `CoordinateConverter`。网格覆盖纬度 $-89^\circ$ 到 $89^\circ$（步长 $0.25^\circ$）、高度 0 到 12 km（步长 250 m）以及四个经度。

**实测结果**见上表：正向 → Bowring → 正向的往返位置误差最大 $1.91\times10^{-6}$ m。Bowring 纬度误差（以 $a\lvert\Delta\varphi\rvert$ 表示）最大 $1.28\times10^{-6}$ m。用 (5.3) 的高度误差最大 $1.52\times10^{-6}$ m，用 (5.6) 的高度误差最大 $3.7\times10^{-9}$ m。仓库代码给出的数字与独立实现完全相同，其 1.5 µm 的高度误差与代码的参考值一致。纬度误差与 Claessens (2019, 表 1) 在更大高度范围内报告的 $2.0\times10^{-6}$ m 量级一致。

**不动点迭代** (5.2) 以 $\varphi_0 = \operatorname{atan2}(Z,(1-e^2)p)$ 为初值、以 $|\varphi_{n+1}-\varphi_n| < 10^{-12}$ rad 为停止条件，需要 1 到 4 次迭代，平均 3.7 次，最多 4 次（例如在 $73.5^\circ$、12 km 处）。在 $\varphi = 45^\circ$、$h = 10$ km 处，各次迭代误差依次如上，比值恒为 $3.4\times10^{-3}$，与预测的压缩因子 $e^2\cos^2 45^\circ = 3.35\times10^{-3}$ 一致。

**两种高度公式的敏感性。** 在 $h = 10$ km 处把精确纬度扰动 $10^{-9}$ rad，(5.3) 给出的 $h$ 在 $45^\circ$ 变化 6.4 mm，在 $89^\circ$ 变化 0.37 m，在 $89.99^\circ$ 变化 36.7 m。公式 (5.6) 在这些纬度上在双精度下都没有变化。由于 Bowring 纬度精确到微米级，这一敏感性在上面的往返测试中看不出来：在 $89.9^\circ$、$89.999^\circ$ 和 $89.99999^\circ$，两个公式给出的 $h$ 误差都在 $10^{-9}$ m 以内。

**点 $Q$。** 在 $\varphi = 53.8^\circ$ 处，从 $S$ 沿内法线走到 $p = 0$ 得到 $z_Q = -34\,530.674$ m，与公式 $-e^2R_N\sin\varphi$ 的结果相差不到 $10^{-10}$ m。

**固定 ENU 坐标系的曲率误差。** 用仓库中的 `geodetic_to_enu`、以 $(45^\circ, 10^\circ, 0)$ 为原点，正北 10 km 的地表点 $U = -7.85$ m，正北 50 km 的地表点 $U = -196.3$ m。用 $45^\circ$ 处的子午圈曲率半径 $M$ 估计 $d^2/(2M)$，得到 7.85 m 和 196.3 m。

---

## 8. Mapping to the code

The reference implementation is `simulation/aerodynamic_model/coordinates_convertor.py`, class `CoordinateConverter`. Angles are passed in degrees and converted with `math.radians`. The code's `N` is this document's $R_N$, `e2` is $e^2$, `e_prime2` is $e'^2$ and the local variable `q` is the reduced latitude $\vartheta$.

| Function | What it implements |
|---|---|
| class constants | $a = 6378137$, $f = 1/298.257223563$, $e^2 = f(2-f)$, $e'^2 = e^2/(1-e^2)$. $b$ is hard-coded as `6356752.314245`, which equals $a(1-f)$ to $1.8\times10^{-7}$ m (Section 1). |
| `geodetic_to_ecef` | Eq. (4.1) exactly, with $R_N = a/\sqrt{1-e^2\sin^2\varphi}$ from Section 3.2. |
| `ecef_to_geodetic` | $\lambda = \operatorname{atan2}(Y,X)$ and $p = \sqrt{X^2+Y^2}$ (Section 5.1). Then Bowring's one-step latitude: `q` $= \vartheta = \operatorname{atan2}(aZ, bp)$ (5.4) and $\varphi$ from (5.5). Height from $h = p/\cos\varphi - R_N$ (5.3), not from (5.6). For $p < 10^{-12}$ m it returns $\varphi = \pm 90^\circ$ and $h = \lvert Z\rvert - b$, which is exact at the poles. The fixed-point iteration (5.2) is not used. |
| `geodetic_to_enu` | $\mathbf r_0$ and $\mathbf r$ from `geodetic_to_ecef` (the reference height $h_0$ enters $\mathbf r_0$ only). $\hat{\mathbf e}_0, \hat{\mathbf n}_0, \hat{\mathbf u}_0$ as in Section 6.1, built from $(\varphi_0,\lambda_0)$. Then $E, N, U$ as dot products with $\mathbf r-\mathbf r_0$, i.e. $\mathbf R^{\mathsf T}(\mathbf r-\mathbf r_0)$ from Section 6.2. |
| `enu_to_geodetic` | $\mathbf r = \mathbf r_0 + E\hat{\mathbf e}_0 + N\hat{\mathbf n}_0 + U\hat{\mathbf u}_0 = \mathbf r_0 + \mathbf R[E\ N\ U]^{\mathsf T}$, then `ecef_to_geodetic` (Bowring). |

The CasADi versions in `simulation/aerodynamic_model/casadi_coordinates_converter.py` use the same formulas. One naming point: `ecef_to_enu_rotation_matrix_expr` stacks $\hat{\mathbf e}_0, \hat{\mathbf n}_0, \hat{\mathbf u}_0$ as *rows*, so that matrix is this document's $\mathbf R^{\mathsf T}$. Accordingly `enu_to_geodetic_expr` multiplies by its transpose, which is $\mathbf R$. The result is consistent with Section 6.2.

**Differences from the derivation.** No formula in the code disagrees with the derivation. Two choices are worth knowing.

1. The height uses (5.3), which divides by $\cos\varphi$. Section 7 shows that with Bowring's latitude this is accurate to 1.5 µm up to $\pm 89^\circ$ and within $10^{-9}$ m at $89.99999^\circ$. It would become sensitive only if $\varphi$ carried larger errors near the poles. Formula (5.6) would remove that sensitivity at no extra cost.
2. The hard-coded $b$ and the $e^2$ computed from $f$ are consistent to $1.8\times10^{-7}$ m, which is far below every other error.

**中文**

参考实现为 `simulation/aerodynamic_model/coordinates_convertor.py` 中的 `CoordinateConverter` 类。角度以度传入，并用 `math.radians` 转换。代码中的 `N` 即本文的 $R_N$，`e2` 即 $e^2$，`e_prime2` 即 $e'^2$，局部变量 `q` 即归化纬度 $\vartheta$。

- 类常量：$a$、$f$、$e^2 = f(2-f)$、$e'^2 = e^2/(1-e^2)$。$b$ 硬编码为 `6356752.314245`，与 $a(1-f)$ 相差 $1.8\times10^{-7}$ m。
- `geodetic_to_ecef`：精确实现式 (4.1)，$R_N$ 取自第 3.2 节。
- `ecef_to_geodetic`：先求 $\lambda = \operatorname{atan2}(Y,X)$ 和 $p$，再用 Bowring 一步公式：`q` $=\vartheta$ 由 (5.4) 给出，$\varphi$ 由 (5.5) 给出。高度用 (5.3) $h = p/\cos\varphi - R_N$，而不是 (5.6)。当 $p < 10^{-12}$ m 时返回 $\varphi = \pm 90^\circ$、$h = |Z| - b$，在极点精确。代码未使用不动点迭代 (5.2)。
- `geodetic_to_enu`：由 `geodetic_to_ecef` 求 $\mathbf r_0$ 和 $\mathbf r$（参考高度 $h_0$ 只进入 $\mathbf r_0$），按第 6.1 节由 $(\varphi_0,\lambda_0)$ 构造三个单位向量，再与 $\mathbf r-\mathbf r_0$ 做点积，即第 6.2 节的 $\mathbf R^{\mathsf T}(\mathbf r-\mathbf r_0)$。
- `enu_to_geodetic`：$\mathbf r = \mathbf r_0 + \mathbf R[E\ N\ U]^{\mathsf T}$，再调用 `ecef_to_geodetic`（Bowring）。

`simulation/aerodynamic_model/casadi_coordinates_converter.py` 中的 CasADi 版本使用相同公式。命名上需注意：`ecef_to_enu_rotation_matrix_expr` 把三个单位向量按*行*排列，所以该矩阵是本文的 $\mathbf R^{\mathsf T}$。相应地，`enu_to_geodetic_expr` 乘以它的转置，也就是 $\mathbf R$，与第 6.2 节一致。

**与推导的差异。** 代码中没有与推导不符的公式，但有两处选择值得了解。

1. 高度使用要除以 $\cos\varphi$ 的 (5.3)。第 7 节表明，配合 Bowring 纬度，它在 $\pm 89^\circ$ 以内精确到 1.5 µm，在 $89.99999^\circ$ 处误差在 $10^{-9}$ m 以内。只有当极点附近的 $\varphi$ 误差更大时它才会变得敏感。改用 (5.6) 可以在不增加计算量的情况下消除这一敏感性。
2. 硬编码的 $b$ 与由 $f$ 计算的 $e^2$ 之间的不一致只有 $1.8\times10^{-7}$ m，远小于其他所有误差。

---

## 9. References

- **Bowring, B. R. (1976).** Transformation from spatial to geographical coordinates. *Survey Review* 23(181): 323–327. doi:[10.1179/sre.1976.23.181.323](https://doi.org/10.1179/sre.1976.23.181.323). Paywalled. The formula (5.5) is quoted here as restated by Claessens (2019).
- **Bowring, B. R. (1985).** The accuracy of geodetic latitude and height equations. *Survey Review* 28(218): 202–206. Cited via Claessens (2019) as the source of the height formula (5.6). Not read directly.
- **Claessens, S. J. (2019).** Efficient transformation from Cartesian to geodetic coordinates. *Computers & Geosciences* 133: 104307. doi:[10.1016/j.cageo.2019.104307](https://doi.org/10.1016/j.cageo.2019.104307). Local copy: `docs/literature/geodesy/papers/claessens2019_cartesian_to_geodetic.pdf` in the thesis repository. Used here: Eqs. 1–3 (forward transformation), lines 48–58 (exact solutions need a quartic, Bowring's method is used with a single iteration), Eqs. 34–36 (Bowring's latitude and height) and Table 1 (maximum errors).
- **Vermeille, H. (2002).** Direct transformation from geocentric coordinates to geodetic coordinates. *Journal of Geodesy* 76: 451–454. doi:[10.1007/s00190-002-0273-6](https://doi.org/10.1007/s00190-002-0273-6). An exact closed-form method. Only the bibliographic data was checked, not the paper's content.

**中文**

- **Bowring (1976)**：从空间坐标到地理坐标的转换，付费文献。式 (5.5) 按 Claessens (2019) 的转述引用。
- **Bowring (1985)**：经 Claessens (2019) 转引，作为高度公式 (5.6) 的出处，未直接阅读原文。
- **Claessens (2019)**：本地副本位于论文仓库 `docs/literature/geodesy/papers/claessens2019_cartesian_to_geodetic.pdf`。本文用到其式 1–3（正向变换）、第 48–58 行（精确解需要求解四次方程，Bowring 方法通常只迭代一次）、式 34–36（Bowring 的纬度与高度公式）以及表 1（最大误差）。
- **Vermeille (2002)**：一种精确的闭式方法。只核对了书目信息，未阅读论文内容。

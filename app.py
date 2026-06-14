import os
import time
import tempfile
import numpy as np
import pandas as pd
import xtgeo
from scipy.spatial import cKDTree
import streamlit as st

# Configure Streamlit page
st.set_page_config(
    page_title="Well Trajectory Optimization Tool",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Helper functions identical to core logic
def gp_to_numpy(gprop, fill=np.nan):
    return np.ma.filled(
        gprop.values,
        fill
    ).astype(np.float64)


def evaluate_well(
    lateral_trajectory,
    grid,
    sweetspot,
    landing_k,
    step=10
):
    pts = xtgeo.Points()
    df_pts = pd.DataFrame(lateral_trajectory, columns=["X_UTME", "Y_UTMN", "Z_TVDSS"])
    pts.dataframe = df_pts
    
    ijk_df = grid.get_ijk_from_points(pts)
    
    in_zone_count = 0
    ss_values = []
    
    ncol = grid.dimensions.ncol
    anchor_row = grid.dimensions.nrow
    nlay = grid.dimensions.nlay
    
    for idx, row in ijk_df.iterrows():
        i = int(row["IX"])
        j = int(row["JY"])
        k = int(row["KZ"])
        
        # Check if cell is within grid boundaries, in landing layer, and active
        if 0 <= i < ncol and 0 <= j < anchor_row and 0 <= k < nlay and k == landing_k:
            in_zone_count += 1
            ss = sweetspot[i, j, k]
            if np.isfinite(ss) and ss > 0:
                ss_values.append(ss)
            else:
                ss_values.append(0.0)
        else:
            ss_values.append(0.0)
            
    confinement_ratio = in_zone_count / len(lateral_trajectory)
    if confinement_ratio < 0.95:
        return -1.0  # Jika kurang dari 95% lintasan berada di layer landing_k, sumur ditolak
        
    ss_values = np.array(ss_values)
    pay_points = np.sum(ss_values > 0)
    pay_ratio = pay_points / len(ss_values)
    
    # Syarat mutlak: lintasan lateral sumur harus 100% berada di dalam grid aktif (NTG = 1)
    if pay_ratio < 1.0:
        return -1.0  # Menolak sumur jika ada bagian lateral yang melintasi grid kosong (NTG = 0)
        
    # 1. Total kontak sweetspot (skor dasar)
    total_contact = np.sum(ss_values) * step
    
    # 2. Rasio grid berkualitas tinggi (di atas median nilai sweetspot aktif di landing layer)
    ss_active = sweetspot[:, :, landing_k][np.isfinite(sweetspot[:, :, landing_k]) & (sweetspot[:, :, landing_k] > 0)]
    threshold_ss = np.nanmedian(ss_active) if len(ss_active) > 0 else 0.0
    
    high_quality_points = np.sum(ss_values >= threshold_ss)
    high_quality_ratio = high_quality_points / len(ss_values)
    
    score = total_contact * high_quality_ratio
    return score


def build_well_plan(
    heel_x,           # Koordinat X heel (meter, UTM)
    heel_y,           # Koordinat Y heel (meter, UTM)
    heel_z,           # Kedalaman TVD heel (meter)
    azimuth,          # Azimuth sumur (derajat, 0-360, North = 0)
    lateral_length_ft,# Panjang lateral/horizontal dalam satuan feet (ft)
    surface_z=0,      # Elevasi permukaan (meter)
    build_rate=3.0,   # Build rate (derajat per 30 meter)
    step=10,          # Resolusi trayektori (meter)
    tree=None,
    ii=None,
    jj=None,
    true_z=None,
    landing_k=None,
    smooth_window=7
):
    theta = np.radians(azimuth)
    
    # Konversi panjang lateral dari feet ke meter
    lateral_length = lateral_length_ft * 0.3048
    
    # Radius of curvature dari build rate (satuan meter)
    br_rad = np.radians(build_rate) / 30.0  # rad/m
    R_c = 1.0 / br_rad                       # Radius (meter)
    build_length = R_c * np.pi / 2.0         # Panjang build section (meter)

    # KOP TVD (meter)
    kop_z = heel_z - R_c
    if kop_z < 0:
        kop_z = 0

    kop_x = heel_x - R_c * np.cos(theta)
    kop_y = heel_y - R_c * np.sin(theta)

    surface_x = kop_x
    surface_y = kop_y

    # Seksi Vertikal (dari permukaan ke KOP)
    z_vert = np.arange(surface_z, kop_z, step)
    if len(z_vert) == 0 or z_vert[-1] != kop_z:
        z_vert = np.append(z_vert, kop_z)
    x_vert = np.full(len(z_vert), surface_x)
    y_vert = np.full(len(z_vert), surface_y)
    vert_traj = np.column_stack([x_vert, y_vert, z_vert])

    # Seksi Build (Kurva Lingkaran dari KOP ke Landing/Heel)
    s_arr = np.arange(0, build_length, step)
    if len(s_arr) == 0 or s_arr[-1] != build_length:
        s_arr = np.append(s_arr, build_length)
    phi = s_arr / R_c
    build_x = kop_x + R_c * (1.0 - np.cos(phi)) * np.cos(theta)
    build_y = kop_y + R_c * (1.0 - np.cos(phi)) * np.sin(theta)
    build_z = kop_z + R_c * np.sin(phi)
    build_traj = np.column_stack([build_x, build_y, build_z])

    # Seksi Horizontal/Lateral (dari Heel ke Toe, mengikuti struktur reservoir)
    lat_s = np.arange(step, lateral_length, step)
    if len(lat_s) == 0 or lat_s[-1] != lateral_length:
        lat_s = np.append(lat_s, lateral_length)
    lat_x = heel_x + lat_s * np.cos(theta)
    lat_y = heel_y + lat_s * np.sin(theta)

    if tree is not None and ii is not None and jj is not None and true_z is not None and landing_k is not None:
        coords_2d = np.column_stack([lat_x, lat_y])
        dist, idx = tree.query(coords_2d)
        lat_z = np.zeros(len(lat_x))
        for idx_pt, cell_idx in enumerate(idx):
            i_cell = ii[cell_idx]
            j_cell = jj[cell_idx]
            lat_z[idx_pt] = true_z[i_cell, j_cell]

        # Filter penghalus (moving average) untuk lat_z agar DLS minimal
        if smooth_window > 1:
            padded = np.pad(lat_z, (smooth_window//2, smooth_window//2), mode='edge')
            smoothed = np.convolve(padded, np.ones(smooth_window)/smooth_window, mode='valid')
            lat_z = smoothed[:len(lat_z)]
    else:
        lat_z = np.full(len(lat_x), heel_z)

    lat_traj = np.column_stack([lat_x, lat_y, lat_z])

    # Gabungkan semua seksi
    trajectory = np.concatenate([
        vert_traj[:-1],
        build_traj[:-1],
        lat_traj
    ], axis=0)

    # Kalkulasi Survey (MD, INC, AZI) - semua dalam meter dan derajat
    x_coords = trajectory[:, 0]
    y_coords = trajectory[:, 1]
    z_coords = trajectory[:, 2]

    md = np.zeros(len(x_coords))   # Measured Depth (meter)
    inc = np.zeros(len(x_coords))  # Inclination (derajat)
    azi = np.zeros(len(x_coords))  # Azimuth (derajat, 0-360)

    for idx_pt in range(1, len(x_coords)):
        dx_pt = x_coords[idx_pt] - x_coords[idx_pt-1]
        dy_pt = y_coords[idx_pt] - y_coords[idx_pt-1]
        dz_pt = z_coords[idx_pt] - z_coords[idx_pt-1]

        ds = np.sqrt(dx_pt**2 + dy_pt**2 + dz_pt**2)
        md[idx_pt] = md[idx_pt-1] + ds

        horizontal = np.sqrt(dx_pt**2 + dy_pt**2)
        inc[idx_pt] = np.degrees(np.arctan2(horizontal, dz_pt))
        azi_val = np.degrees(np.arctan2(dx_pt, dy_pt))
        azi[idx_pt] = (azi_val + 360.0) % 360.0

    survey = np.column_stack([md, inc, azi])

    return {
        "Surface": (surface_x, surface_y, surface_z),
        "KOP": (kop_x, kop_y, kop_z),
        "Landing": (heel_x, heel_y, heel_z),
        "Heel": (heel_x, heel_y, heel_z),
        "Toe": (lat_x[-1], lat_y[-1], lat_z[-1]),
        "Trajectory": trajectory,
        "LateralTrajectory": lat_traj,
        "BuildTrajectory": build_traj,
        "VerticalTrajectory": vert_traj,
        "Survey": survey
    }

# Streamlit cached loader to speed up subsequent runs
@st.cache_resource
def load_grid_and_properties(grid_path):
    grid = xtgeo.grid_from_file(grid_path, fformat="grdecl")
    hcpv = xtgeo.gridproperty_from_file(grid_path, name="HCPVOIL", grid=grid, fformat="grdecl")
    permx = xtgeo.gridproperty_from_file(grid_path, name="PERMX", grid=grid, fformat="grdecl")
    ntg = xtgeo.gridproperty_from_file(grid_path, name="NTG", grid=grid, fformat="grdecl")

    hcpv_arr = gp_to_numpy(hcpv)
    perm_arr = gp_to_numpy(permx)
    ntg_arr = gp_to_numpy(ntg, fill=0)

    sweetspot = hcpv_arr * perm_arr * ntg_arr
    return grid, sweetspot, ntg_arr

# APP LAYOUT
st.title("🎯 Well Trajectory Optimization Tool")
st.markdown("Aplikasi web interaktif untuk mencari lintasan sumur horizontal optimum berdasarkan model geologi reservoir (.GRDECL).")

# Sidebar: Inputs
st.sidebar.header("Optimization Parameters")

# Choice of file loading
grid_source = st.sidebar.radio("Grid Source:", ["Upload File (.GRDECL)", "Input Local File Path"])

grid_path_to_load = None
uploaded_file = None

if grid_source == "Upload File (.GRDECL)":
    uploaded_file = st.sidebar.file_uploader("Upload Grid File (.GRDECL):", type=["grdecl"])
    if uploaded_file is not None:
        # Save the uploaded file to a stable temporary file path based on name and size to ensure cache hits
        temp_dir = tempfile.gettempdir()
        stable_name = f"uploaded_{uploaded_file.size}_{uploaded_file.name}"
        # Filter special characters
        stable_name = "".join(c for c in stable_name if c.isalnum() or c in "._-")
        stable_path = os.path.join(temp_dir, stable_name)
        
        # Write only if not already written
        if not os.path.exists(stable_path):
            with open(stable_path, "wb") as f:
                f.write(uploaded_file.getvalue())
        grid_path_to_load = stable_path
else:
    # Scan current directory for defaults
    local_files = [f for f in os.listdir(".") if f.lower().endswith(".grdecl")]
    default_grid_text = "OPTIM_HOR.GRDECL" if "OPTIM_HOR.GRDECL" in local_files else ""
    grid_file_path = st.sidebar.text_input("Grid File Path:", value=default_grid_text, placeholder="e.g. OPTIM_HOR.GRDECL")
    if grid_file_path:
        grid_path_to_load = grid_file_path

# Basic Parameters
lateral_length_ft = st.sidebar.number_input("Lateral Well Length (ft):", min_value=100, max_value=10000, value=1000, step=100)

with st.sidebar.expander("Advanced Settings", expanded=False):
    build_rate = st.number_input("Build Rate (deg/30m):", min_value=0.5, max_value=20.0, value=3.0, step=0.5)
    step_size = st.number_input("Resolution Step Size (m):", min_value=1, max_value=100, value=10, step=1)
    percentile = st.number_input("Sweetspot Percentile Threshold (%):", min_value=50, max_value=99, value=90, step=1)
    azimuth_step = st.number_input("Azimuth Search Step (deg):", min_value=1, max_value=45, value=5, step=1)
    tolerance = st.number_input("Confinement Tolerance (m):", min_value=0.1, max_value=10.0, value=2.0, step=0.1)

# Export Settings
st.sidebar.header("Export Configuration")
export_dir = st.sidebar.text_input("Export Folder Path (blank for temp/default directory):", value="")
export_prefix = st.sidebar.text_input("Export File Prefix:", value="Best")

# Main Page Action
if st.button("🚀 Start Optimization", type="primary"):
    if not grid_path_to_load or not os.path.exists(grid_path_to_load):
        st.error("Error: Please upload a grid file or specify a valid local file path.")
    else:
        # Determine actual export folder
        final_export_dir = export_dir.strip() if export_dir.strip() else os.path.dirname(os.path.abspath(grid_path_to_load))
        final_prefix = export_prefix.strip() if export_prefix.strip() else "Best"

        # Start execution status box
        with st.status("Running Trajectory Optimization...", expanded=True) as status:
            try:
                status.write("Loading grid and property arrays (caching for speed)...")
                grid, sweetspot, ntg_arr = load_grid_and_properties(grid_path_to_load)
                
                # Auto-detect landing layer
                layer_scores = np.nansum(sweetspot, axis=(0, 1))
                landing_k = int(np.argmax(layer_scores))
                status.write(f"Detected Landing Layer: **K-Index {landing_k}**")

                status.write("Computing true cell centers and boundaries...")
                ncol, nrow = grid.dimensions.ncol, grid.dimensions.nrow
                true_x = np.zeros((ncol, nrow))
                true_y = np.zeros((ncol, nrow))
                true_z = np.zeros((ncol, nrow))
                true_top = np.zeros((ncol, nrow))
                true_base = np.zeros((ncol, nrow))

                for i in range(ncol):
                    for j in range(nrow):
                        try:
                            corners = grid.get_xyz_cell_corners((i, j, landing_k))
                            c = np.array(corners).reshape(8, 3)
                            true_x[i, j] = np.mean(c[:, 0])
                            true_y[i, j] = np.mean(c[:, 1])
                            true_z[i, j] = np.mean(c[:, 2])
                            true_top[i, j] = np.mean(c[:4, 2])
                            true_base[i, j] = np.mean(c[4:, 2])
                        except Exception:
                            true_x[i, j] = np.nan
                            true_y[i, j] = np.nan
                            true_z[i, j] = np.nan
                            true_top[i, j] = np.nan
                            true_base[i, j] = np.nan

                valid_mask = (
                    np.isfinite(true_x) &
                    np.isfinite(true_y) &
                    (ntg_arr[:, :, landing_k] > 0)
                )

                ii, jj = np.where(valid_mask)
                pts = np.column_stack([true_x[valid_mask], true_y[valid_mask]])
                tree = cKDTree(pts)

                # Select candidate heels
                ss_layer = sweetspot[:, :, landing_k]
                threshold = np.nanpercentile(ss_layer, percentile)
                candidate_mask = (ss_layer >= threshold)
                heel_i, heel_j = np.where(candidate_mask)

                num_heels = len(heel_i)
                status.write(f"Found **{num_heels}** candidate heel cells above {percentile}th percentile.")
                
                # Looping heel evaluations
                status.write("Evaluating well paths and azimuth ranges...")
                progress_bar = st.progress(0.0)

                global_best_score = -1.0
                global_best_traj = None
                global_best_info = None
                global_best_well = None

                for index, (ii_cell, jj_cell) in enumerate(zip(heel_i, heel_j)):
                    progress_bar.progress((index + 1) / num_heels)
                    
                    x0 = true_x[ii_cell, jj_cell]
                    y0 = true_y[ii_cell, jj_cell]
                    z0 = true_z[ii_cell, jj_cell]

                    if not np.isfinite(x0):
                        continue

                    for azimuth in range(0, 360, azimuth_step):
                        well = build_well_plan(
                            heel_x=x0,
                            heel_y=y0,
                            heel_z=z0,
                            azimuth=azimuth,
                            lateral_length_ft=lateral_length_ft,
                            build_rate=build_rate,
                            step=step_size,
                            tree=tree,
                            ii=ii,
                            jj=jj,
                            true_z=true_z,
                            landing_k=landing_k
                        )

                        traj = well["Trajectory"]
                        score = evaluate_well(
                            well["LateralTrajectory"],
                            grid,
                            sweetspot,
                            landing_k,
                            step=step_size
                        )

                        if score > global_best_score:
                            global_best_score = score
                            global_best_traj = traj.copy()
                            global_best_info = {
                                "Length": lateral_length_ft,
                                "HeelX": x0,
                                "HeelY": y0,
                                "HeelZ": z0,
                                "Azimuth": azimuth,
                                "Score": score,
                                "Surface": well["Surface"],
                                "KOP": well["KOP"],
                                "Landing": well["Landing"],
                                "Toe": well["Toe"]
                            }
                            global_best_well = well

                if global_best_info is None or global_best_score < 0:
                    status.update(label="Optimization failed", state="error")
                    st.error("No valid well trajectory could satisfy the reservoir constraints.")
                else:
                    # RENDER AND MEMORY SAVE
                    survey_df = pd.DataFrame(global_best_well["Survey"], columns=["MD", "INC", "AZI"])
                    summary_df = pd.DataFrame([global_best_info])
                    
                    traj_df = pd.DataFrame(global_best_traj, columns=["X", "Y", "Z"])
                    traj_df["Z"] = -traj_df["Z"].abs()  # Format Z to negative for Petrel compatibility
                    traj_df["MD"] = global_best_well["Survey"][:, 0]

                    # Convert to bytes in memory for browser downloads (ensures cloud deployment works)
                    survey_bytes = survey_df.to_csv(index=False).encode('utf-8')
                    summary_bytes = summary_df.to_csv(index=False).encode('utf-8')
                    traj_bytes = traj_df.to_csv(index=False).encode('utf-8')

                    # Write files to folder locally if writable
                    try:
                        if not os.path.exists(final_export_dir):
                            os.makedirs(final_export_dir, exist_ok=True)
                        survey_df.to_csv(os.path.join(final_export_dir, f"{final_prefix}_WellSurvey.csv"), index=False)
                        summary_df.to_csv(os.path.join(final_export_dir, f"{final_prefix}_OptimizationSummary.csv"), index=False)
                        traj_df.to_csv(os.path.join(final_export_dir, f"{final_prefix}_Trajectory.csv"), index=False)
                        status.write(f"Saved local copies to folder: `{final_export_dir}`")
                    except Exception:
                        status.write("Note: Saved output files in memory for browser download (skipping folder export due to permissions).")

                    # Mark st.status complete
                    status.update(label="Optimization completed successfully!", state="complete")
                    st.balloons()

                    # DISPLAY RESULTS
                    st.success(f"### 🎯 Optimal Well Found! (Score: {global_best_score:.2f})")
                    
                    # Columns for key metrics
                    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                    m_col1.metric("Well Score", f"{global_best_score:.2f}")
                    m_col2.metric("Optimal Azimuth", f"{global_best_info['Azimuth']}°")
                    m_col3.metric("Heel Depth (Z_TVDSS)", f"{-abs(global_best_info['HeelZ']):.2f} m")
                    m_col4.metric("Toe Depth (Z_TVDSS)", f"{-abs(global_best_info['Toe'][2]):.2f} m")

                    # Extended summary table
                    details = {
                        "Parameter": ["Surface Coordinate (X, Y)", "KOP Depth (TVD)", "Heel Coordinate (X, Y)", "Toe Coordinate (X, Y)"],
                        "Value": [
                            f"({global_best_info['Surface'][0]:.1f}, {global_best_info['Surface'][1]:.1f})",
                            f"{global_best_info['KOP'][2]:.2f} m",
                            f"({global_best_info['HeelX']:.1f}, {global_best_info['HeelY']:.1f})",
                            f"({global_best_info['Toe'][0]:.1f}, {global_best_info['Toe'][1]:.1f})"
                        ]
                    }
                    st.table(pd.DataFrame(details))

                    # DOWNLOAD BUTTONS (Streamlit Web Feature)
                    st.subheader("📥 Download Output Files")
                    dl_col1, dl_col2, dl_col3 = st.columns(3)
                    
                    dl_col1.download_button(
                        label="Download Trajectory CSV",
                        data=traj_bytes,
                        file_name=f"{final_prefix}_Trajectory.csv",
                        mime="text/csv"
                    )
                    dl_col2.download_button(
                        label="Download Well Survey CSV",
                        data=survey_bytes,
                        file_name=f"{final_prefix}_WellSurvey.csv",
                        mime="text/csv"
                    )
                    dl_col3.download_button(
                        label="Download Optimization Summary CSV",
                        data=summary_bytes,
                        file_name=f"{final_prefix}_OptimizationSummary.csv",
                        mime="text/csv"
                    )

            except Exception as e:
                import traceback
                error_trace = traceback.format_exc()
                status.update(label="Optimization failed due to an error", state="error")
                st.error(f"Error executing optimization: {str(e)}")
                st.code(error_trace)

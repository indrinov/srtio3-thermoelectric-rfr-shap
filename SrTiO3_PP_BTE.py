import os
import glob
import pandas as pd


def parse_boltztrap_trace(filename, tau=1.0e-14, kappa_l=6.0):
    """
    Mem-parsing file .trace BoltzTraP dan menghitung ZT termoelektrik.
    """
    print(f"Membaca file: {filename}...")

    if not os.path.exists(filename):
        trace_files = sorted(glob.glob("*.trace"))
        if not trace_files:
            raise FileNotFoundError(f"File {filename} tidak ditemukan.")
        filename = trace_files[0]
        print(f"File tidak ditemukan. Menggunakan: {filename}")

    # Tambahkan header=None agar baris data pertama tidak terpotong menjadi header
    df = pd.read_csv(filename, sep=r"\s+", comment='#', header=None)

    if df.shape[1] == 10:
        df.columns = [
            'Ef_Ry', 'T', 'Carrier_Conc', 'DOS_ef',
            'S', 'Sigma_tau', 'RH', 'Kappa_e_tau', 'Cv', 'Chi'
        ]
        # Konversi Potensial Kimia (Ef) dari Rydberg ke eV
        chem_pot_ev = df['Ef_Ry'] * 13.605693
        
    elif df.shape[1] >= 12:
        df.columns = [
            'T', 'Chem_Pot', 'Carrier_Conc',
            'S_xx', 'S_yy', 'S_zz',
            'Sigma_tau_xx', 'Sigma_tau_yy', 'Sigma_tau_zz',
            'Kappa_e_tau_xx', 'Kappa_e_tau_yy', 'Kappa_e_tau_zz'
        ]
        chem_pot_ev = df['Chem_Pot'] * 13.605693
    else:
        raise ValueError(f"Format file .trace tidak sesuai. Jumlah kolom: {df.shape[1]}.")

    if 'S' in df.columns:
        S = df['S']
        sigma_tau = df['Sigma_tau']
        kappa_e_tau = df['Kappa_e_tau']
    else:
        S = (df['S_xx'] + df['S_yy'] + df['S_zz']) / 3.0
        sigma_tau = (df['Sigma_tau_xx'] + df['Sigma_tau_yy'] + df['Sigma_tau_zz']) / 3.0
        kappa_e_tau = (df['Kappa_e_tau_xx'] + df['Kappa_e_tau_yy'] + df['Kappa_e_tau_zz']) / 3.0

    sigma = sigma_tau * tau
    kappa_e = kappa_e_tau * tau
    kappa_total = kappa_e + kappa_l

    # Power factor dan ZT
    power_factor = (S ** 2) * sigma
    zt = (power_factor * df['T']) / kappa_total

    result_df = pd.DataFrame({
        'Temperature_K': df['T'],
        'Chemical_Potential_eV': chem_pot_ev,
        'Carrier_Concentration': df['Carrier_Conc'],
        'DOS_ef': df.get('DOS_ef', pd.Series([None] * len(df), index=df.index)),
        'Seebeck_Coefficient': S,
        'Electrical_Conductivity': sigma,
        'Electronic_Thermal_Cond': kappa_e,
        'Lattice_Thermal_Cond': kappa_l,
        'Power_Factor': power_factor,
        'ZT': zt,
    })

    return result_df


if __name__ == "__main__":
    input_file = "interpolation.trace"

    try:
        df_processed = parse_boltztrap_trace(input_file, tau=1.0e-14, kappa_l=6.0)
        output_csv = "dataset_termoelektrik_2.csv"
        df_processed.to_csv(output_csv, index=False)
        print(f"\nBerhasil! Data telah diparsing dan disimpan ke: {output_csv}")
        print(df_processed[['Temperature_K', 'Chemical_Potential_eV', 'Carrier_Concentration', 'Power_Factor', 'ZT']].head())

    except FileNotFoundError as e:
        print(e)
    except ValueError as e:
        print(f"Format file tidak sesuai: {e}")

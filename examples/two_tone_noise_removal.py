"""Common-mode noise removal for multitone resonator readout.

An off-resonance tone is used as a template for noise shared with the
on-resonance tone. The template is fit per channel (gain/phase or
frequency/dissipation) in the frequency domain and subtracted below `lp_freq`.
"""
import numpy as np
import scipy.signal as sig
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
# Basic helpers
# ----------------------------------------------------------------------------
def to_gain_phase(z):
    """Complex IQ -> (gain, unwrapped phase in rad)."""
    return np.abs(z), np.unwrap(np.angle(z))


def _psd(x, fs, scale=1.0, nperseg=None):
    """Welch PSD of x / scale with the DC bin dropped (for log axes)."""
    nperseg = nperseg or len(x) // 10
    f, S = sig.welch(x / scale, fs=fs, window='hann', nperseg=nperseg)
    return f[1:], S[1:]


def psd_db(x, fs, scale=1.0, nperseg=None):
    """Welch PSD in dB (DC bin dropped). Use scale=carrier for dBc/Hz."""
    f, S = _psd(x, fs, scale, nperseg)
    return f, 10 * np.log10(S)


dbc_psd = psd_db  # backwards-compatible alias (the two functions were identical)


def lowpass(x, fs, cutoff, order=4):
    """Zero-phase Butterworth lowpass (mean removed first to avoid edge transients)."""
    sos = sig.butter(order, cutoff, btype='low', fs=fs, output='sos')
    return sig.sosfiltfilt(sos, x - x.mean())


def plot_gain_phase_psd(axes, z, fs, carrier, nperseg, label=None, **kw):
    """Plot gain (axes[0]) and phase (axes[1]) dBc/Hz PSDs of complex IQ data z."""
    g, p = to_gain_phase(z)
    for ax, x, scale, name in zip(axes, (g, p), (carrier, 1.0), ('Gain', 'Phase')):
        f, S = psd_db(x, fs, scale, nperseg)
        ax.semilogx(f, S, label=f'{label}: {name}' if label else None, **kw)


# ----------------------------------------------------------------------------
# Core cleaning
# ----------------------------------------------------------------------------
def remove_common_noise(data, template, fs, lp_freq, nperseg=None):
    """
    Core cleaning step, independent of units/basis.

    data, template: (2, n_samples) detrended arrays (two channels each).
    Fits data ~= H * template per channel and subtracts it below lp_freq.

    Returns clean (2, n_samples), f_coarse, H_coarse (2, n_coarse).
    """
    N = data.shape[-1]
    nperseg = nperseg or N // 10
    freqs_full = np.fft.rfftfreq(N, 1 / fs)

    clean = np.zeros_like(data)
    H_coarse = []
    for r in range(2):
        f_coarse, Pxx = sig.welch(template[r], fs=fs, window='hann', nperseg=nperseg)
        _, Pxy = sig.csd(template[r], data[r], fs=fs, window='hann', nperseg=nperseg)
        H = Pxy / Pxx                                   # data ~= H * template
        H_coarse.append(H)

        # interpolate onto the full rfft grid, zero above the cutoff
        H_full = (np.interp(freqs_full, f_coarse, H.real)
                  + 1j * np.interp(freqs_full, f_coarse, H.imag))
        H_full[freqs_full > lp_freq] = 0
        clean[r] = data[r] - np.fft.irfft(H_full * np.fft.rfft(template[r]), n=N)

    return clean, f_coarse, np.array(H_coarse)


def _clean_pair(on, off, fs, lp_freq, nperseg):
    """
    Detrend, clean, and restore the on-res operating point.

    on, off: (2, n_samples). Returns data, template, clean, out, f_coarse, H,
    where `out` is `clean` with the on-res means added back.
    """
    on = np.asarray(on, dtype=float)
    off = np.asarray(off, dtype=float)
    on_means = on.mean(axis=-1, keepdims=True)
    data = sig.detrend(on, axis=-1, type='linear')
    template = sig.detrend(off, axis=-1, type='linear')

    clean, f_coarse, H = remove_common_noise(data, template, fs, lp_freq, nperseg)
    return data, template, clean, clean + on_means, f_coarse, H


# ----------------------------------------------------------------------------
# Plotting for a single on/off pair
# ----------------------------------------------------------------------------
def _plot_timestreams(data, clean, template, names, units, fs, lp_freq):
    """
    Overlay on-res and off-res (template) time streams, before and after cleaning.
    data, clean, template: (2, n_samples), detrended. Streams are lowpassed at
    lp_freq (or just mean-subtracted if lp_freq is at or above Nyquist).
    """
    cutoff = lp_freq if lp_freq < fs / 2 else None

    def smooth(x):
        return x - x.mean() if cutoff is None else lowpass(x, fs, cutoff)

    t = np.arange(data.shape[-1]) / fs
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True, sharey='row')
    for c, (title, on_data) in enumerate((('Before cleaning', data),
                                          ('After cleaning', clean))):
        for r in range(2):
            ax = axes[r, c]
            ax.plot(t, smooth(template[r]), color='tab:orange', lw=1, alpha=0.8,
                    label='Off-res (template)')
            ax.plot(t, smooth(on_data[r]), color='tab:blue', lw=1, alpha=0.8,
                    label='On-res')
            ax.set_title(f'{names[r]}: {title}')
            ax.grid(True, alpha=0.3)
            if r == 1:
                ax.set_xlabel('Time [s]')
            if c == 0:
                ax.set_ylabel(units[r])
    axes[0, 0].legend(loc='upper right')
    note = f'lowpassed at {cutoff:g} Hz' if cutoff is not None else 'mean-subtracted'
    fig.suptitle(f'Time streams ({note})')
    fig.tight_layout()
    plt.show()


def _plot_before_after(chans_before, chans_after, names, fs, scales, nperseg,
                       lp_freq, ylabel, ylim, linear_psd=False, f0=None):
    """
    Overlay before/after PSDs of two channels on a single axis.

    linear_psd=False: dB PSD on semilog-x axes.
    linear_psd=True:  linear PSD on log-log axes.
    """
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for chans, tag, kw in ((chans_before, 'Before', dict(alpha=0.5)),
                           (chans_after, 'After', {})):
        for x, name, scale in zip(chans, names, scales):
            label = f'{tag}: {name}'
            if linear_psd:
                f, S = _psd(x, fs, scale, nperseg)
                ax.loglog(f, S, label=label, **kw)
            else:
                f, S = psd_db(x, fs, scale, nperseg)
                ax.semilogx(f, S, label=label, **kw)
    ax.axvline(lp_freq, color='k', ls=':', alpha=0.4, label='lp_freq')
    ax.set(xlabel='Frequency [Hz]', ylabel=ylabel)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    if f0 is not None:
        fig.suptitle(f'PSD Before and After cleaning for resonance at f={f0 / 1e6} MHz')
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------
# Public cleaning entry points
# ----------------------------------------------------------------------------
def noise_removal_two_tone(I_on, Q_on, I_off, Q_off, fs, lp_freq,
                           nperseg=None, return_coeffs=False, plot=True,
                           plot_timestreams=True, ylim=(-110, -40)):
    """Input I/Q, cleaned in gain/phase. Returns cleaned I, Q. PSDs in dBc/Hz."""
    z_on = np.asarray(I_on) + 1j * np.asarray(Q_on)
    z_off = np.asarray(I_off) + 1j * np.asarray(Q_off)
    gain_on, phase_on = to_gain_phase(z_on)
    gain_off, phase_off = to_gain_phase(z_off)

    on = np.array([gain_on, phase_on])
    off = np.array([gain_off, phase_off])
    data, template, clean, out, f_coarse, H = _clean_pair(on, off, fs, lp_freq, nperseg)

    if plot:
        _plot_before_after(on, out, ('Gain', 'Phase'), fs, (gain_on.mean(), 1.0),
                           nperseg, lp_freq, 'Noise [dBc/Hz]', ylim)
        if plot_timestreams:
            _plot_timestreams(data, clean, template, ('Gain', 'Phase'),
                              ('Gain [ADC units]', 'Phase [rad]'), fs, lp_freq)

    I_out, Q_out = out[0] * np.cos(out[1]), out[0] * np.sin(out[1])
    if return_coeffs:
        return I_out, Q_out, f_coarse, H
    return I_out, Q_out


def noise_removal_two_tone_freq_diss(freq_on, diss_on, freq_off, diss_off, f0, fs,
                                     lp_freq, nperseg=None, return_coeffs=False,
                                     plot=True, plot_timestreams=True, ylim=None):
    """
    Input and output in frequency/dissipation units (e.g. Hz), cleaned directly
    in that basis. Returns cleaned freq, diss.

    If f0 is given, the PSDs are plotted normalized by f0, in (df/f)^2/Hz on
    log-log axes. If f0 is None they are plotted in data units.
    """
    on = np.array([freq_on, diss_on])
    off = np.array([freq_off, diss_off])
    data, template, clean, out, f_coarse, H = _clean_pair(on, off, fs, lp_freq, nperseg)

    if plot:
        if f0:
            names, scale, ylabel = ('df/f', 'diss/f'), f0, 'Noise [(df/f)$^2$/Hz]'
        else:
            names, scale, ylabel = ('Freq', 'Diss'), 1.0, 'Noise [data units$^2$/Hz]'
        _plot_before_after(on, out, names, fs, (scale, scale), nperseg, lp_freq,
                           ylabel, ylim, linear_psd=True, f0=f0)
        if plot_timestreams:
            _plot_timestreams(data, clean, template, ('Freq', 'Diss'),
                              ('Freq [data units]', 'Diss [data units]'), fs, lp_freq)

    if return_coeffs:
        return out[0], out[1], f_coarse, H
    return out[0], out[1]


# ----------------------------------------------------------------------------
# Template scans across tones
# ----------------------------------------------------------------------------
def _scan_setup(n_tones, on_tone, tones, tone_freqs, freq_label, abs_diff, fmt):
    """Shared bookkeeping: which tones, their separations, labels, order and colors."""
    tones = [t for t in range(n_tones) if t != on_tone] if tones is None else list(tones)
    signed = tone_freqs is not None and not abs_diff

    if tone_freqs is None:
        values = np.asarray(tones, dtype=float)
        labels = [f'Tone {t}' for t in tones]
        x_label = 'Template tone index'
        legend_title = 'Template tone'
        dist = values - values.min()
    else:
        tone_freqs = np.asarray(tone_freqs, dtype=float)
        values = tone_freqs[tones] - tone_freqs[on_tone]
        if abs_diff:
            values = np.abs(values)
        labels = [f'{fmt.format(v)} {freq_label}' for v in values]
        prefix, suffix = ('Template - tone', '') if signed else ('|Template - tone', '|')
        x_label = f'{prefix} {on_tone}{suffix} frequency [{freq_label}]'
        legend_title = 'Template - on tone' if signed else '|Template - on tone|'
        dist = np.abs(values)

    order = np.argsort(values)                    # legend / line order
    zrank = np.empty(len(tones))                  # nearest tones drawn on top
    zrank[np.argsort(-dist)] = np.arange(len(tones))

    cmap = plt.get_cmap('coolwarm' if signed else 'viridis')
    color_of = np.empty((len(tones), 4))          # color for each entry of `tones`
    color_of[order] = cmap(np.linspace(0, 1, len(tones)))

    return dict(tones=tones, values=values, labels=labels, x_label=x_label,
                legend_title=legend_title, order=order, zrank=zrank, color_of=color_of)


def plot_template_scan(dataIQ, fs, lp_freq, nperseg=None,
                       tones=None, on_tone=0, ylim=(-110, -40),
                       tone_freqs=None, freq_label='Hz', abs_diff=False,
                       legend_ncol=1, fmt='{:+.3g}'):
    """
    Plot gain/phase PSD (dBc/Hz) of tone `on_tone` before cleaning and after
    cleaning with each other tone as the template. Each cleaned curve is labeled
    in the legend with its frequency difference from the on tone.

    dataIQ:       (2, n_tones, n_samples), axis 0 = [I, Q]
    tone_freqs:   optional (n_tones,) tone frequencies; without it, legend shows tone index
    freq_label:   units for the legend entries, e.g. 'MHz'
    abs_diff:     label with |difference| instead of the signed difference
    legend_ncol:  number of legend columns (raise this for many tones)
    fmt:          number format for the difference, e.g. '{:+.3g}' or '{:.2f}'
    """
    dataIQ = np.asarray(dataIQ)
    s = _scan_setup(dataIQ.shape[1], on_tone, tones, tone_freqs, freq_label, abs_diff, fmt)

    z_on = dataIQ[0, on_tone] + 1j * dataIQ[1, on_tone]
    carrier = np.abs(z_on).mean()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharex=True, sharey=True)
    plot_gain_phase_psd(axes, z_on, fs, carrier, nperseg, color='k', lw=2, zorder=100)
    axes[0].plot([], [], 'k', lw=2, label=f'Tone {on_tone} (uncleaned)')   # legend entry

    for i in s['order']:
        t = s['tones'][i]
        I_c, Q_c = noise_removal_two_tone(z_on.real, z_on.imag, dataIQ[0, t], dataIQ[1, t],
                                          fs, lp_freq, nperseg=nperseg, plot=False)
        plot_gain_phase_psd(axes, I_c + 1j * Q_c, fs, carrier, nperseg,
                            color=s['color_of'][i], alpha=0.7, lw=1, zorder=s['zrank'][i])
        axes[0].plot([], [], color=s['color_of'][i], lw=1.5, label=s['labels'][i])

    for ax, title in zip(axes, ('Gain', 'Phase')):
        ax.axvline(lp_freq, color='k', ls=':', alpha=0.4)
        ax.set_title(f'{title}: tone {on_tone} cleaned with each tone')
        ax.set_xlabel('Frequency [Hz]')
        ax.grid(True, which='both', alpha=0.3)
        if ylim is not None:
            ax.set_ylim(ylim)
    axes[0].set_ylabel('Noise [dBc/Hz]')

    # reserve the right-hand strip of the figure for the legend
    handles, leg_labels = axes[0].get_legend_handles_labels()
    right = 0.80 if legend_ncol == 1 else min(0.80, 0.9 - 0.08 * legend_ncol)
    fig.tight_layout(rect=(0, 0, right, 1))
    fig.legend(handles, leg_labels, loc='center left', bbox_to_anchor=(right, 0.5),
               ncol=legend_ncol, title=s['legend_title'], fontsize='small', frameon=True)
    plt.show()


def plot_template_correlation(dataIQ, fs, tones=None, on_tone=0,
                              tone_freqs=None, freq_label='Hz', abs_diff=False,
                              fmt='{:+.3g}', lp_freq=None):
    """
    Plot the correlation coefficient between the gain/phase time streams of
    `on_tone` and each other tone versus frequency separation.

    dataIQ:       (2, n_tones, n_samples), axis 0 = [I, Q]
    tone_freqs:   optional (n_tones,) tone frequencies; without it, x axis is tone index
    lp_freq:      if given, lowpass the time streams at this cutoff (Hz, below
                  Nyquist) before correlating. None = unfiltered.

    Returns dict with tones, separation and gain/phase correlations
    (in the same order as `tones`).
    """
    dataIQ = np.asarray(dataIQ)
    s = _scan_setup(dataIQ.shape[1], on_tone, tones, tone_freqs, freq_label, abs_diff, fmt)

    def gain_phase(t):
        g, p = to_gain_phase(dataIQ[0, t] + 1j * dataIQ[1, t])
        if lp_freq is not None:
            g, p = lowpass(g, fs, lp_freq), lowpass(p, fs, lp_freq)
        return g, p

    g_on, p_on = gain_phase(on_tone)
    corr = np.array([[np.corrcoef(g_on, g)[0, 1], np.corrcoef(p_on, p)[0, 1]]
                     for g, p in map(gain_phase, s['tones'])])      # (n_templates, 2)

    filt_note = 'unfiltered' if lp_freq is None else f'lowpassed at {lp_freq:g} Hz'
    fig, axes = plt.subplots(1, 2, figsize=(15, 4), sharex=True, sharey=True)
    for ax, c, name in zip(axes, corr.T, ('Gain', 'Phase')):
        ax.plot(s['values'][s['order']], c[s['order']], '-', color='gray', lw=0.8, alpha=0.5)
        ax.scatter(s['values'], c, c=s['color_of'], s=30, zorder=3)
        ax.axhline(0, color='k', lw=0.8, alpha=0.5)
        ax.set_title(f'{name}: correlation of tone {on_tone} with each tone ({filt_note})')
        ax.set_xlabel(s['x_label'])
        ax.set_ylim(-1.05, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('Correlation coefficient')
    fig.tight_layout()
    plt.show()

    return {'tones': np.array(s['tones']), 'separation': s['values'],
            'corr_gain': corr[:, 0], 'corr_phase': corr[:, 1]}
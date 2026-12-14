import logging
import logging.config

from rfsocinterface.analysis.psd import ComputeNoisePSD, PlotPSD, PsdBasis, plot_psd_df_over_f, plot_resonator_report, plot_correlated_timestreams
from two_tone_noise_removal import noise_removal_two_tone,noise_removal_two_tone_freq_diss, plot_template_scan, plot_template_correlation
from rfsocinterface.core.data import *
from rfsocinterface.analysis import *
import pdb
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path

from rfsocinterface.core.data.routines import RemoveCosmicRays


if __name__ == '__main__':
    #logging.config.fileConfig('rfsocinterface/logging.conf')
    #_logger = logging.getLogger('rfsocinterface')
    #_logger.handlers[0].setLevel(logging.INFO)

    lp_filter_freq = 244
    hp_filter_freq = 0.001
    noise_removal_lp_filt_freq = 0 # Filter disabled if set to 0
    ds_factor = 1

    dataset = 'data_freq'
    datasets = ['/vdsets/data_freq_diss']

    find_fwhm = FindFWHM(
        'az',
        [241],
    )

    noise_removal_offres = RemoveElectronicsNoise(
        template_selection_indices='offres',
    )
    noise_removal_onres = RemoveElectronicsNoise(
        template_selection_indices='onres',
        lp_filt_freq=50,
        fspace = False
        
    )
    cosmic_ray_removal = RemoveCosmicRays()
    noise_removal = RemoveElectronicsNoise()
    lp_filter = LowPassFilter(filter_freq=lp_filter_freq, datasets=datasets)
    hp_filter = HighPassFilter(filter_freq=hp_filter_freq, datasets=datasets)
    clean_tod = CleanTOD(dataset=dataset)
    compute_psd = ComputeNoisePSD(PsdBasis.GAIN_PHASE, PsdBasis.FREQ_DISS, cut_time=2)
    psd_plotter = PlotPSD(
        PsdBasis.GAIN_PHASE,
        show=True,
    )
    bin_tod_to_map = BinTODIntoMap(
        hp_filter_freq=hp_filter_freq,
        lp_filter_freq=lp_filter_freq,
        beam_map_mode=True,
        dataset=dataset,
        # az_trim=0,
        # za_trim=0,
        dpix=0.03,
    )
    plotter = PlotMap(show=False, max_abs_threshold=0.4, keep_figure_open=False)
    #make_video = MakeVideo(
    #    lp_filter_freq=lp_filter_freq,
    #    block_size_s=0.1,
    #    dpix=0.08,
    #    az_trim=0,
    #    za_trim=0,
    #    # show=True,
    #    # savefile='test.gif',
    #)

    analyze_beammap = AnalyzeBeamMap()
    plot_beammap = PlotBeamMap()

    pipeline = Pipeline([
        #cosmic_ray_removal,
        #noise_removal_offres,
        #noise_removal_onres,
        #noise_removal,
        #compute_psd,
        #psd_plotter,
        #hp_filter,
        #lp_filter,
        #clean_tod,
        #bin_tod_to_map,
        # plotter,
        # make_video,
        # find_fwhm,
        # analyze_beammap,
        #plot_beammap,
    ])


    date = '20261212'
    setnums = np.array([ 1001])#, 1005, 1006, 1007, 1008, 1009, 1010])
    pdata = pipeline.from_tod(date, setnums[0])
    #pdb.set_trace()
    #plot_template_correlation(pdata.data_IQ, fs = 488.24, tone_freqs = pdata.baseband_freqs )
    #pdata.freq
    t1 = pdata.onres_ind[1]
    t2 = t1+1
    clean_I, clean_Q = noise_removal_two_tone(
            pdata.data_IQ[0,t1],
            pdata.data_IQ[1, t1],
            pdata.data_IQ[0, t2],
            pdata.data_IQ[1, t2],
            fs=488.24,
            lp_freq=488.24,
            plot=True
        )
    pdb.set_trace()
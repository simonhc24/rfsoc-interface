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
        PsdBasis.FREQ_DISS,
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
        #noise_removal_offres,
        #noise_removal_onres,
        #noise_removal,
        compute_psd,
        psd_plotter,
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


    date = '20261028'
    setnums = np.array([ 1003])#, 1005, 1006, 1007, 1008, 1009, 1010])

    psd_fd_obj_list = []



    for setnum in setnums:
        # NOTE: If you run from_consolidated_data, but you haven't initialized it yet
        # this will cause the error. Make sure to run `pipeline.from_tod` or
        # `ConsolidatedData.from_tod` first to ensure that the file is initialized
        # properly. After it's been run once, you can then use `pipeline.from_consolidated_data` 
        # to run the pipeline starting  from the consolidated data without issues
        # I'll fix this at some point so that the error is handled more gracefully
        # pdata = pipeline.from_consolidated_data(date, setnum)
        pdata = pipeline.from_tod(date, setnum)
        psd_fd_obj_list.append(pdata['psd/freq_diss/psd'])
        psd_fd_obj_list.append(pdata['psd/freq_diss/psd'])

    psd_fd_avg = np.mean(np.array(psd_fd_obj_list), axis=0)
    clean_I, clean_Q = noise_removal_two_tone(pdata.data_IQ[0, 3], pdata.data_IQ[1, 3], pdata.data_IQ[0, 2], pdata.data_IQ[1, 2], fs = 488.24, lp_freq = 488.24, plot = False)
    clean_I_2, clean_Q_2 = noise_removal_two_tone(pdata.data_IQ[0, 4], pdata.data_IQ[1, 4], pdata.data_IQ[0, 5], pdata.data_IQ[1, 5], fs = 488.24, lp_freq = 488.24, plot = False)

    IQ_to_fd_angle = pdata.IQ_to_freq_diss_angle[3]
    clean_fd = (clean_I + 1j*clean_Q)*np.exp(1j*(IQ_to_fd_angle + np.pi/2))/(pdata.adc_units_to_hz[3])
    off_fd = (clean_I_2 + 1j*clean_Q_2) * np.exp(1j*(pdata.IQ_to_freq_diss_angle[4] ))/(pdata.adc_units_to_hz[4])
    noise_removal_two_tone_freq_diss(np.real(clean_fd), np.imag(clean_fd),np.real(off_fd), np.imag(off_fd),f0 = pdata.detector_f()[-1], fs = 488.24, lp_freq = 1, nperseg=len(clean_fd)//10)

    plot_template_scan(pdata.data_IQ, 488.244,488.244, len(pdata.data_IQ[0,0])//10, tones=None, on_tone=3, tone_freqs=pdata.baseband_freqs-pdata.baseband_freqs[3], abs_diff=True)
    plot_template_correlation(pdata.data_IQ, 488.244, tones=None, on_tone=0, tone_freqs=pdata.baseband_freqs-pdata.baseband_freqs[0], abs_diff=True, lp_freq = 1)

    #plot_correlated_timestreams(pdata.data_freq_diss[0, 0, :], pdata.data_freq_diss[1, 0, :], pdata.data_freq_diss[0, -1, :], pdata.data_freq_diss[1, -1, :],  lp_freq = 1,fs = 488.244,)
    

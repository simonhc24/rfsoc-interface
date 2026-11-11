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
        show=False,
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
        cosmic_ray_removal,
        #noise_removal_offres,
        #noise_removal_onres,
        #noise_removal,
        #compute_psd,
        #psd_plotter,
        hp_filter,
        #lp_filter,
        #clean_tod,
        #bin_tod_to_map,
        # plotter,
        # make_video,
        # find_fwhm,
        # analyze_beammap,
        #plot_beammap,
    ])


    date = '20261106'
    setnums = np.array([ 1009])#, 1005, 1006, 1007, 1008, 1009, 1010])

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
        #psd_fd_obj_list.append(pdata['psd/freq_diss/psd'])
        #psd_fd_obj_list.append(pdata['psd/freq_diss/psd'])

    onres_ind = np.asarray(pdata.onres_ind)
    offres_ind = np.asarray(pdata.offres_ind)

    #psd_fd_avg = np.mean(np.array(psd_fd_obj_list), axis=0)
    onres_ind_1 = 0
    onres_ind_2 = -1
    # Find the closest off-resonance index to each on-resonance index
    off_ind_1 = np.argmin(np.abs(offres_ind - onres_ind[onres_ind_1]))
    off_ind_2 = np.argmin(np.abs(offres_ind - onres_ind[onres_ind_2]))
    if off_ind_1 == off_ind_2:
        off_ind_2 = off_ind_2+1

    off_ind_1 = offres_ind[off_ind_1]
    off_ind_2 = offres_ind[off_ind_2]
    print(off_ind_1, off_ind_2)

    noise_removal_two_tone(
        pdata.data_IQ[0, off_ind_1],
        pdata.data_IQ[1, off_ind_1], 
        pdata.data_IQ[0, off_ind_2],
        pdata.data_IQ[1, off_ind_2],  
        fs=488.24,
        lp_freq=488.24,
        plot=True
        )
    # Clean first on-resonance timestream using its nearest off-resonance
    clean_I, clean_Q = noise_removal_two_tone(
        pdata.data_IQ[0, onres_ind[onres_ind_1]],
        pdata.data_IQ[1, onres_ind[onres_ind_1]],
        pdata.data_IQ[0, off_ind_1],
        pdata.data_IQ[1, off_ind_1],
        fs=488.24,
        lp_freq=488.24,
        plot=True
    )

    # Clean second on-resonance timestream using its nearest off-resonance
    clean_I_2, clean_Q_2 = noise_removal_two_tone(
        pdata.data_IQ[0, onres_ind[onres_ind_2]],
        pdata.data_IQ[1, onres_ind[onres_ind_2]],
        pdata.data_IQ[0, off_ind_2],
        pdata.data_IQ[1, off_ind_2],
        fs=488.24,
        lp_freq=488.24,
        plot=True
    )

    # Convert to frequency dissipation
    IQ_to_fd_angle = pdata.IQ_to_freq_diss_angle

    clean_fd = (
        (clean_I + 1j * clean_Q)
        * np.exp(1j * IQ_to_fd_angle[onres_ind[onres_ind_1]])
        / pdata.adc_units_to_hz[onres_ind[onres_ind_1]]
    )

    off_fd = (
        (clean_I_2 + 1j * clean_Q_2)
        * np.exp(1j * IQ_to_fd_angle[onres_ind[onres_ind_2]])
        / pdata.adc_units_to_hz[onres_ind[onres_ind_2]]
    )

    # Frequency dissipation noise removal
    noise_removal_two_tone_freq_diss(
        np.real(clean_fd), np.imag(clean_fd),
        np.real(off_fd), np.imag(off_fd),
        f0=pdata.detector_f()[onres_ind[onres_ind_1]],
        fs=488.24,
        lp_freq=488.24,
        nperseg=len(clean_fd)//10
    )

    noise_removal_two_tone_freq_diss(
        np.real(off_fd), np.imag(off_fd),
        np.real(clean_fd), np.imag(clean_fd),
        f0=pdata.detector_f()[onres_ind[onres_ind_1]],
        fs=488.24,
        lp_freq=488.24,
        nperseg=len(clean_fd)//10
    )

    # Plot correlated timestreams
    plot_correlated_timestreams(
        clean_I, clean_Q,
        clean_I_2, clean_Q_2,
        pdata.sweep_data_I[onres_ind[0]],
        pdata.sweep_data_Q[onres_ind[0]],
        pdata.sweep_data_I[onres_ind[1]],
        pdata.sweep_data_Q[onres_ind[1]],
        lp_freq=100,
        fs=488.244
    )

    

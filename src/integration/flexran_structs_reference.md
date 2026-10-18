# Tham chiếu struct FlexRAN cho các task sau

COMMON là input (const); DATA_PARAMS là input/output; DATA_PTRS là output.
FlexRAN sở hữu buffer: không đổi pointer, cấp phát lại hay suy ra dung lượng từ khai báo.
Include lte_bs_rx_priv.h, lte_bs_rx_def.h, lte_bs_rx_ext.h từ SDK thật.
Các typedef dưới đây chỉ là snapshot tài liệu, KHÔNG chép vào source.
Giữ macro build SDK: VT_FIX_MEAR_PUSCH, VT_MEAS_REPORT_IND, VT_TO_FO_AGC_PUSCH,
VT_IRC_PUSCH, VT_ADAPT_PUSCH. Header SDK chưa có trong repository.

## Thông tin cần xác nhận trước adapter thật
- Layout I/Q, stride, capacity, thứ tự carrier, scale/AGC của pointer float.
- Công thức flatten allocation/slot/user của RBStart, subcStart, NumRBs.
- Cách equalizer nhận channel 14 symbol: chEst_usr_fl chỉ có hai slot;
  chưa biết cách ghi chSlope, derotation và channel từng data symbol.
- Quy tắc chuyển SnrSubfr/softDecSinrdB thành SNR dB; freqOffset là CFO, không phải Doppler.
- Nguồn Doppler và timestamp/cache SRS age. Không dùng số giả để lấp feature thiếu.
- DATA_PTRS là output theo đồ án; prepare có thể mượn buffer LS sẵn có hoặc lấy
  LS/SRS từ context riêng nếu output không được đọc.
- Chỉ định hướng SISO, normal CP, allocation liên tục không hopping.
  MIMO/IRC, Cat-M, thiếu SRS hoặc SRS khác băng phải fallback đến khi kiểm chứng.

## COMMON: giữ thứ tự trường và nhánh macro
~~~c
typedef struct tLteBsRxCommonParams {
    uint32_t nListRunning;
    uint32_t carrierId;
    uint32_t isTimerMode;
    int16_t Ncell_id;
    int16_t CPType;
    uint16_t numPUSCH;
    uint16_t numPUCCH;
    uint16_t numSRSChan;
    uint16_t rxFrameNumber;
    uint16_t subframeNumber;
    int16_t uldl_config;
    int16_t special_subframe_config;
    uint8_t subframe_type[MAX_SUBFR_PER_FRAME];
    int16_t tdd_ack_nack_bundling;
    int16_t tdd_ack_nack_multiplex;
    int16_t slotNum;
    int16_t Nrb_sc;
    int16_t Nul_symb;
    int16_t K;
    int16_t row_a_fft_size;
    int16_t L;
    int16_t L_tdd_sp;
    int16_t MI;
    int16_t Nrx_antennas;
    uint32_t currTti;
    uint32_t numIqPerSfn;
    int8_t srsSubframeEnable;
    int8_t srsPilotSymbol;
    int16_t srsStartRB;
    int16_t srsRBLength;
    int16_t groupHoppingEnabled;
    int16_t sequenceHoppingEnabled;
    int16_t n1_DMRS;
    int16_t delta_ss;
    int16_t InfoHoppingBitsMode;
    int16_t pilotCarrierSymbol;
    uint8_t cvec_ul[7 * NUM_LTE_SLOTS_PER_FRAME];
    uint8_t PRSbits[RUP32B(7 * NUM_LTE_SLOTS_PER_FRAME)];
    int16_t PUSCHNumSubBands;
    int8_t delta_shift_PUCCH;
    int8_t N2_rb;
    int8_t N1_cs;
    int16_t c_var;
    int16_t d_var;
    int16_t var1;
    int16_t var2;
    int16_t N_RB_PUCCH;
    int16_t df;
    uint32_t Fs;
    int16_t Nul_rb;
    int16_t Nul_rb_fft;
    int16_t NusedE;
    uint8_t frameDuplexType;
    uint8_t channelBandwidth;
    int16_t Nfft;
    int16_t expoNfft;
    int16_t Ncp;
    int16_t Ncp0;
    int16_t ThermalNoisePwr;
    int16_t unusedRB;
    uint32_t pucchFormat2DetThreshold;
    int16_t Temperature[8];
    uint16_t noiseDemodMeasFlag;
    uint16_t rxIntMeasFlag;
    uint16_t rxTherNoiseFlag;
    uint16_t noiseFloorMeasFlag;
    uint16_t rssiPuschChanMeasFlag;
    int16_t pucchShortenedFlag;
    int16_t PuschShortenFlag[MAX_NUM_PUSCH_LTE];
    int16_t RbUsedFlag[MAX_LTE_PRB];
#ifndef VT_FIX_MEAR_PUSCH
    float RxInRip_RB[MAX_LTE_PRB];
    float RxInRSSI_RB[MAX_LTE_PRB];
    float RxInRip_UE[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
    float RxInRSSI_UE[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
    uint16_t RxInRip_RB_dB[MAX_LTE_PRB];
    uint16_t RxInRSSI_RB_dB[MAX_LTE_PRB];
    uint16_t RxInRip_UE_dB[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
    uint16_t RxInRSSI_UE_dB[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
#else
    float RxInRip_RB[MAX_LTE_PRB];
    float RxInRSSI_RB[MAX_LTE_PRB];
    float RxInRip_UE[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
    float RxInRSSI_UE[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
    float RxInRip_UE_PUSCH[MAX_NUM_PUSCH_LTE];
    float RxInRSSI_UE_PUSCH[MAX_NUM_PUSCH_LTE];
    uint16_t RxInRip_RB_dB[MAX_LTE_PRB];
    uint16_t RxInRSSI_RB_dB[MAX_LTE_PRB];
    uint16_t RxInRip_UE_dB[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
    uint16_t RxInRSSI_UE_dB[MAX_NUM_PUSCH_LTE + MAX_NUM_PUCCH_LTE];
    uint16_t RxInRip_UE_PUSCH_dB[MAX_NUM_PUSCH_LTE];
    uint16_t RxInRSSI_UE_PUSCH_dB[MAX_NUM_PUSCH_LTE];
#ifdef VT_MEAS_REPORT_IND
    float RxInRip_UE_PUCCH[MAX_NUM_PUCCH_LTE];
    float RxInRSSI_UE_PUCCH[MAX_NUM_PUCCH_LTE];
    uint16_t RxInRip_UE_PUCCH_dB[MAX_NUM_PUCCH_LTE];
    uint16_t RxInRSSI_UE_PUCCH_dB[MAX_NUM_PUCCH_LTE];
#endif
#endif
    int16_t Expo_MaxSymb[MAX_NUM_ANT_LTE * NUM_LTE_SLOTS_PER_SUBFR];
    int16_t InitFlag;
#ifdef VT_TO_FO_AGC_PUSCH
    float nFO[MAX_NUM_PUSCH_LTE];
    float nTO[MAX_NUM_PUSCH_LTE];
    int16_t nAgc[MAX_NUM_PUSCH_LTE];
#endif
    uint16_t noiseDemodAverScale;
    void *pLtePhyStatsSubFrameCtx;
    int16_t NumSubFrameHop;
    uint32_t nBbdevMode;
} LTE_BS_RX_COMMON_PARAMS, *PLTE_BS_RX_COMMON_PARAMS;
~~~

## DATA_PARAMS: giữ thứ tự trường và kích thước
~~~c
typedef struct tLteBsRxDataParams {
    uint16_t ChanId[MAX_NUM_PUSCH_LTE];
    uint8_t carrierId[MAX_NUM_PUSCH_LTE];
    uint8_t irc_enable[MAX_NUM_PUSCH_LTE];
    uint8_t catm_enable[MAX_NUM_PUSCH_LTE];
    uint16_t catm_repetition_num[MAX_NUM_PUSCH_LTE];
    uint16_t catm_harq_prc[MAX_NUM_PUSCH_LTE];
    uint16_t cat_repetition_max[MAX_NUM_PUSCH_LTE];
    uint32_t scramblerInitValue[MAX_NUM_PUSCH_LTE];
    int16_t puschRftuningSymbols[MAX_NUM_PUSCH_LTE];
    int16_t subcStart[MAX_NUM_PUSCH_ALLOC_TYPE1 * NUM_LTE_SLOTS_PER_SUBFR * MAX_NUM_PUSCH_LTE];
    uint16_t RBStart[MAX_NUM_PUSCH_ALLOC_TYPE1 * NUM_LTE_SLOTS_PER_SUBFR * MAX_NUM_PUSCH_LTE];
    uint8_t NumRBs[MAX_NUM_PUSCH_ALLOC_TYPE1 * MAX_NUM_PUSCH_LTE];
    uint8_t TotalRBs[MAX_NUM_PUSCH_LTE];
    int8_t Qm[MAX_NUM_PUSCH_LTE];
    int8_t mcsType[MAX_NUM_PUSCH_LTE];
    uint8_t NumRbAlloc[MAX_NUM_PUSCH_LTE];
    int16_t Mpusch_sc[MAX_NUM_PUSCH_ALLOC_TYPE1 * MAX_NUM_PUSCH_LTE];
    int16_t TotalMsc[MAX_NUM_PUSCH_LTE];
    int16_t PuschHoppingEnable[MAX_NUM_PUSCH_LTE];
    int16_t Mu_mimo[MAX_NUM_PUSCH_LTE];
    int16_t MimoUserIndex[MAX_NUM_PUSCH_LTE];
    uint16_t MimoUserNum;
    uint16_t SnrSubfr[MAX_NUM_ANT_LTE * NUM_LTE_SLOTS_PER_SUBFR * MAX_NUM_PUSCH_LTE];
    uint32_t ul_CQI[MAX_NUM_PUSCH_LTE];
    uint8_t softDecSinrdB[MAX_NUM_PUSCH_LTE]; /* API-dB, demapper */
    int16_t freqOffset[MAX_NUM_PUSCH_LTE]; /* CFO Hz */
    int32_t timeAveragedFreqErr[NUM_LTE_SLOTS_PER_SUBFR * MAX_NUM_PUSCH_LTE]; /* S15.16 */
    int8_t TimingAdvance[MAX_NUM_PUSCH_LTE];
    uint32_t G[MAX_NUM_PUSCH_LTE];
    uint8_t n2_DMRS[MAX_NUM_PUSCH_LTE];
    uint8_t NumRbAvg[MAX_NUM_PUSCH_LTE];
    uint32_t descrIndex[MAX_NUM_PUSCH_LTE];
    PLTE_BS_UE_VARS ueVars[MAX_NUM_PUSCH_LTE];
    uint8_t mSetDefaults[MAX_NUM_PUSCH_LTE];
    uint32_t numPUSCH;
    uint32_t harqRntiIndex[MAX_NUM_PUSCH_LTE];
    uint16_t rssiChanMeasFlag[MAX_NUM_PUSCH_LTE];
    uint16_t noiseDemodMeasFlag[MAX_NUM_PUSCH_LTE];
    uint16_t signalLevelMeasFlag[MAX_NUM_PUSCH_LTE];
    uint16_t noiseDemodAverScale[MAX_NUM_PUSCH_LTE];
    uint16_t sigLevelAverScale[MAX_NUM_PUSCH_LTE];
    int32_t RxRssi_AntSlot[MAX_NUM_ANT_LTE * NUM_LTE_SLOTS_PER_SUBFR * MAX_NUM_PUSCH_LTE];
    int16_t TotalPuschMscIrc;
    int16_t TotalPuschNrbIrc;
    int16_t TotalPuschNrbIrcHopp;
    int16_t movingAvgEnabl[MAX_NUM_PUSCH_LTE];
    int16_t NsfHop[MAX_NUM_PUSCH_LTE];
    int16_t MovingAvgScale[MAX_NUM_PUSCH_LTE * NUM_LTE_SLOTS_PER_SUBFR];
    int16_t MovingAvgMemLength[MAX_NUM_PUSCH_LTE];
} LTE_BS_RX_DATA_PARAMS, *PLTE_BS_RX_DATA_PARAMS;
~~~

## DATA_PTRS: nguyên văn attachment người dùng
~~~c

typedef struct tLteBsRxDataPtrs
{
    float *r_barPtrTable_fl[34][60];
    float *r_barCyclicShiftPtrTable_fl[12];

    // PUSCH data subcarriers
    float *dataSubc_fl
        [MAX_PUSCH_DATASYMB_PER_SUBF]
        [MAX_NUM_ANT_LTE];

    float *dataSubc_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [MAX_PUSCH_DATASYMB_PER_SUBF]
        [MAX_NUM_ANT_LTE];

    float *dataSubc_usr_fl_dst
        [MAX_NUM_PUSCH_LTE]
        [MAX_PUSCH_DATASYMB_PER_SUBF]
        [MAX_NUM_ANT_LTE];

    // Least Squares channel estimation
    float *lsChEst_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *lsChEst_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    // Channel estimation
    float *chEst_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *chEst_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    // Noise estimation
    float *nsEst_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *nsEst_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    // Channel slope estimation
    float *chSlopeEst_fl[MAX_NUM_ANT_LTE];

    float *chSlope_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [MAX_NUM_ANT_LTE];

#ifdef VT_IRC_PUSCH

    // IRC-related buffers
    float *rnn_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE]
        [MAX_NUM_ANT_LTE];

    float *rnn_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE]
        [MAX_NUM_ANT_LTE];

    float *wmatrix_fl[MAX_NUM_ANT_LTE];

    float *wmatrix_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [MAX_NUM_ANT_LTE];

    float *dmrs_ref_fl[NUM_LTE_SLOTS_PER_SUBFR];

    float *dmrs_ref_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [NUM_LTE_SLOTS_PER_SUBFR];

    float *yDs_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *yDs_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

#endif

#ifdef VT_ADAPT_PUSCH

    float *mmseNoise
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

#endif

    // Channel power and noise variance
    // Per pilot, antenna, and slot
    float *chanPwrEst_pilotAntChan_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *noiseVarEst_pilotAntChan_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    // Per user, averaged over antennas and pilots
    float chanPwrEst_chan_fl[MAX_NUM_PUSCH_LTE];

    float noiseVarEst_chan_fl[MAX_NUM_PUSCH_LTE];

    float *chanPwrEst_dsymChan_fl[MAX_NUM_PUSCH_LTE];

    float *noisePwrEst_dsymChan_fl[MAX_NUM_PUSCH_LTE];

    // PUSCH error and SINR estimation
    float mErrAvgPusch_fl[2 * MAX_NUM_PUSCH_LTE];

    float mErrPusch_fl[2 * MAX_NUM_PUSCH_LTE];

    float sinrPusch_fl[MAX_NUM_PUSCH_LTE];

    float phaseOffset[MAX_NUM_PUSCH_LTE];

    // IDFT input estimation
    float *zEst_fl[MAX_NUM_PUSCH_LTE];

    int16_t *Idft_in_fx[MAX_NUM_PUSCH_LTE];

    int16_t *Idft_out_fx[MAX_NUM_PUSCH_LTE];

    // int32_t *noiseVarEst_subc_fx;

    float *DescrInBufPusch_fl;

    // float *ahEstDerotation_fl
    //     [MAX_LTE_SYM_PER_SFR][MAX_NUM_ANT_LTE];

    // Original commented-out declarations
    // float *chanPwrEst_pilotAntChan_fl
    //     [NUM_LTE_SLOTS_PER_SUBFR][MAX_NUM_ANT_LTE];
    // float *chanPwrEst_dsymChan_fl[MAX_NUM_PUSCH_LTE];
    // float *chanPwrEst_chan_fl;
    // float *noiseVarEst_pilotAntChan_fl
    //     [NUM_LTE_SLOTS_PER_SUBFR][MAX_NUM_ANT_LTE];
    // float *noisePwrEst_dsymChan_fl[MAX_NUM_PUSCH_LTE];
    // float *noiseVarEst_chan_fl;

    // MIMO buffers
    float *mimo_r_uv_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_PUSCH_LTE];

    float *mimo_usr_GPtr_fl[MAX_NUM_PUSCH_LTE];

    /*
    float *idftoutAnt0[MAX_NUM_PUSCH_LTE];
    float *idftoutAnt1[MAX_NUM_PUSCH_LTE];
    float *idftoutAnt2[MAX_NUM_PUSCH_LTE];
    float *idftoutAnt3[MAX_NUM_PUSCH_LTE];
    float *idftoutAnt4[MAX_NUM_PUSCH_LTE];
    float *idftoutAnt5[MAX_NUM_PUSCH_LTE];
    float *idftoutAnt6[MAX_NUM_PUSCH_LTE];
    float *idftoutAnt7[MAX_NUM_PUSCH_LTE];

    float *MimoTmSampAnt0[MAX_UE_PER_UL_MU_MIMO];
    float *MimoTmSampAnt1[MAX_UE_PER_UL_MU_MIMO];
    float *MimoTmSampAnt2[MAX_UE_PER_UL_MU_MIMO];
    float *MimoTmSampAnt3[MAX_UE_PER_UL_MU_MIMO];
    float *MimoTmSampAnt4[MAX_UE_PER_UL_MU_MIMO];
    float *MimoTmSampAnt5[MAX_UE_PER_UL_MU_MIMO];
    float *MimoTmSampAnt6[MAX_UE_PER_UL_MU_MIMO];
    float *MimoTmSampAnt7[MAX_UE_PER_UL_MU_MIMO];
    */

    // Active IDFT output pointers
    float *idftoutAnt0;
    float *idftoutAnt1;
    float *idftoutAnt2;
    float *idftoutAnt3;
    float *idftoutAnt4;
    float *idftoutAnt5;
    float *idftoutAnt6;
    float *idftoutAnt7;

    // Active MIMO time-domain sample pointers
    float *MimoTmSampAnt0;
    float *MimoTmSampAnt1;
    float *MimoTmSampAnt2;
    float *MimoTmSampAnt3;
    float *MimoTmSampAnt4;
    float *MimoTmSampAnt5;
    float *MimoTmSampAnt6;
    float *MimoTmSampAnt7;

    // MIMO noise power and matrix buffers
    float *mimo_noisePwr_fl;
    float *mimo_GPtr_fl;
    float *mimo_noisePwrUsr_fl;
    float *mimo_H_conjH_fl;

    // MIMO channel estimation
    float *mimoChEst_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *mimoChEst_slope_fl[MAX_NUM_ANT_LTE];

    float *mimoChEst_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *mimoChEst_slope_usr_fl
        [MAX_NUM_PUSCH_LTE]
        [MAX_NUM_ANT_LTE];

    // float *mErrAvgPusch_fl;
    // float *sinrPusch_fl;

    // Soft-bit buffers
    float *muxSoftBitsBuf_fl;

    int8_t *cqiSoftBitsBuf_fx;

    int8_t *bDetSoft;

    float *scratchBuf_fl;

    // float *ahEstDerotation_fl
    //     [MAX_LTE_SYM_PER_SFR][MAX_NUM_ANT_LTE];

    // Time derotation and noise estimation
    float *timeDerotation_usr_fl[MAX_NUM_PUSCH_LTE];

    float *noiseVarEst_subc_usr_fl[MAX_NUM_PUSCH_LTE];

    float *timeDerotation_fl;

    // Per-RB channel power and noise variance
    float *chanPwrEst_pilotAntRb_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *noiseVarEst_pilotAntRb_fl
        [NUM_LTE_SLOTS_PER_SUBFR]
        [MAX_NUM_ANT_LTE];

    float *chanPwrEst_rb_fl;

    float *noiseVarEst_rb_fl;

    float *noiseVarEst_subc_fl;

} LTE_BS_RX_DATA_PTRS, *PLTE_BS_RX_DATA_PTRS;

~~~
